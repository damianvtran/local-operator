"""Owner-session Team Bridge Crossing ops on the native ``bridge`` tool (RFC §5).

WHY A SEPARATE MODULE AND DYNAMIC SCHEMA INJECTION.
The ``bridge`` tool's base JSON schema (``BridgeToolParams``) is billed on every
turn of every session and pinned by ``scripts/bench_context_budget.py``, where
child subagent arms have only a few tokens of headroom. Declaring Crossing ops
and fields directly on ``BridgeToolParams`` would tax every child subagent and
every tenant without Crossing enabled. Instead, :func:`extend_bridge_crossing_schema`
injects the Crossing op words and compact fields ONLY on owner-facing main
sessions when ``crossing_enabled`` is true — adding ZERO bytes/tokens to child
subagent arms and non-Crossing sessions.

AUTHORITY & SECURITY INVARIANTS.
* Reads and credential policy receipts carry ``external_read_taint: True``
  and set ``runtime.run_external_read_tainted = True`` because cross-tenant
  requests and channels carry untrusted external organization names, notes, and
  topics.
* Every mutating op (:data:`CROSSING_MUTATING_OPS`) acts AS THE HUMAN OWNER,
  takes the strict owner fence, requires an exact target-bound operator command
  witness from ``harness/owner_turn.py``, re-verifies that exact witness inside
  ``pre_http_guard`` before every HTTP dispatch, and refuses if this run is
  external-read tainted.
* Agents can NEVER approve/reject outbound approvals, release/discard inbound
  approvals, or start Team trials. Those invented op names are refused up front
  pointing the operator to Team Bridge -> Approvals or the Radient Console, and
  this module never invokes any approval or billing endpoint.
"""

from __future__ import annotations

import copy
import json
import logging
import re
import unicodedata
from collections.abc import Mapping
from typing import Any

from local_operator.harness.bridge_egress import EXTERNAL_READ_TAINT_KEY
from local_operator.harness.message_types import BRIDGE_UNTRUSTED_CLAUSE

from . import secret_guard
from .client import crossing_advertised
from .inline_data import bound_inline_data_payload
from .types import (
    CONVERSATION_ID_PATTERN,
    CROSSING_CHANNEL_STATUSES,
    CROSSING_CREDENTIAL_DIRECTIONS,
    CROSSING_CREDENTIAL_MODES,
    CROSSING_REQUEST_DIRECTIONS,
    CROSSING_REQUEST_ID_PATTERN,
    CROSSING_REQUEST_MODES,
    CROSSING_REQUEST_STATUSES,
    CROSSING_TENANT_ID_PATTERN,
)

logger = logging.getLogger(__name__)

_POLICY_GET = "crossing_get_credential_policy"
_POLICY_UPDATE = "crossing_update_credential_policy"
_POLICY_TARGET_KEYS = frozenset({"op", "channel_id", "partner_tenant_id", "name", "org_name"})

CROSSING_READ_OPS: tuple[str, ...] = ("crossing_list", _POLICY_GET)
CROSSING_MUTATING_OPS: tuple[str, ...] = (
    "crossing_request",
    "crossing_accept",
    "crossing_decline",
    "crossing_withdraw",
    "crossing_rename",
    "crossing_disconnect",
    _POLICY_UPDATE,
)
CROSSING_OPS: tuple[str, ...] = (*CROSSING_READ_OPS, *CROSSING_MUTATING_OPS)

#: Human-only Crossing operations that an agent must NEVER execute (RFC §5.1).
#: Refused by name before any fence or validation, directing the operator to
#: Team Bridge -> Approvals or the Radient Console.
CROSSING_HUMAN_ONLY_OPS: frozenset[str] = frozenset(
    {
        "crossing_approve",
        "crossing_reject",
        "crossing_release",
        "crossing_discard",
        "crossing_approve_outbound",
        "crossing_reject_outbound",
        "crossing_release_inbound",
        "crossing_discard_inbound",
        "crossing_outbound_approve",
        "crossing_outbound_reject",
        "crossing_inbound_release",
        "crossing_inbound_discard",
        "approve_outbound",
        "reject_outbound",
        "release_inbound",
        "discard_inbound",
        "crossing_start_trial",
        "start_team_trial",
        "crossing_trial",
    }
)

OWNER_CONFIRMATION_REQUIRED = "owner_confirmation_required"

_CONVERSATION_ID_RE = re.compile(CONVERSATION_ID_PATTERN)
_REQUEST_ID_RE = re.compile(CROSSING_REQUEST_ID_PATTERN)
_TENANT_ID_RE = re.compile(CROSSING_TENANT_ID_PATTERN)
_EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
_CROSSING_LIST_SCOPES = frozenset({"all", "requests", "channels"})
# ListChannels has no pagination cursor. agent-server's bridgeConversationQueryLimit
# silently resets requests above 100 to 50, despite the service accepting 200.
_CROSSING_LIST_LIMIT = 100

#: Allowed argument keys per Crossing op (closed set; unknown keys refuse).
_OP_ALLOWED_KEYS: dict[str, frozenset[str]] = {
    "crossing_list": frozenset({"op", "scope", "direction", "status", "limit"}),
    "crossing_request": frozenset(
        {"op", "mode", "target_email", "name", "channel_id", "topic", "note"}
    ),
    "crossing_accept": frozenset({"op", "request_id", "tenant_id", "name"}),
    "crossing_decline": frozenset({"op", "request_id", "tenant_id"}),
    "crossing_withdraw": frozenset({"op", "request_id"}),
    "crossing_rename": frozenset({"op", "channel_id", "name"}),
    "crossing_disconnect": frozenset({"op", "channel_id", "name", "org_name", "tenant_id"}),
    _POLICY_GET: _POLICY_TARGET_KEYS,
    _POLICY_UPDATE: _POLICY_TARGET_KEYS | {"direction", "mode"},
}

#: Compact Crossing fields injected ONLY on owner-facing main sessions when
#: ``crossing_enabled`` is true. Existing ``BridgeToolParams`` fields
#: (``channel_id``, ``name``, ``topic``, ``limit``) are reused directly.
_CROSSING_SCHEMA_PROPERTIES: dict[str, dict[str, Any]] = {
    "request_id": {
        "type": "string",
        "description": "External channel request id (bcr_...).",
    },
    "target_email": {
        "type": "string",
        "description": "External invitee.",
    },
    "mode": {
        "type": "string",
        "enum": [*CROSSING_REQUEST_MODES, *CROSSING_CREDENTIAL_MODES],
    },
    "note": {
        "type": "string",
        "description": "Invite note.",
    },
    "direction": {
        "type": "string",
        "enum": [*CROSSING_REQUEST_DIRECTIONS, *CROSSING_CREDENTIAL_DIRECTIONS],
    },
    "scope": {
        "type": "string",
        "enum": ["all", "requests", "channels"],
    },
    "tenant_id": {
        "type": "string",
        "description": "Accept/decline/disconnect org.",
    },
    "org_name": {
        "type": "string",
        "description": "Partner org name.",
    },
    "partner_tenant_id": {
        "type": "string",
        "description": "See guide://credential-sharing.",
    },
}


def crossing_enabled_for_runtime(runtime: Any) -> bool:
    """Use the same hub capability for discovery and privileged policy dispatch."""
    explicit = getattr(runtime, "crossing_enabled", None)
    if isinstance(explicit, bool):
        return explicit
    base_url = str(
        getattr(getattr(runtime, "client", None), "base_url", "")
        or getattr(getattr(runtime, "owner", None), "canonical_base_url", "")
        or ""
    )
    return bool(crossing_advertised(base_url))


def extend_bridge_crossing_schema(
    schema: dict[str, Any],
    *,
    crossing_enabled: bool = False,
    is_owner_session: bool = False,
) -> dict[str, Any]:
    """Extend the ``bridge`` tool JSON schema with Crossing ops when eligible.

    STRICT BUDGET GATE: returns ``schema`` itself (byte-identical, zero added
    tokens) unless BOTH ``crossing_enabled`` AND ``is_owner_session`` are true.
    Child subagent arms and non-Crossing sessions therefore pay zero tokens.
    """
    if not crossing_enabled or not is_owner_session:
        return schema
    patched = copy.deepcopy(schema)
    props = patched.get("properties")
    if isinstance(props, dict):
        op_schema = props.get("op")
        if isinstance(op_schema, dict) and isinstance(op_schema.get("enum"), list):
            existing = op_schema["enum"]
            op_schema["enum"] = [*existing, *[w for w in CROSSING_OPS if w not in existing]]
        for key, spec in _CROSSING_SCHEMA_PROPERTIES.items():
            if key not in props:
                props[key] = copy.deepcopy(spec)
    return patched


def crossing_human_only_refusal(op: str) -> dict[str, Any]:
    """Typed refusal for human-only Crossing approval or Team trial ops."""
    if "trial" in op:
        return _error(
            # i18n: ignore model-facing tool refusal
            "Team trials can only be started by your owner in the Radient Console — "
            "this tool cannot start billing trials.",
            code="not_permitted",
        )
    return _error(
        # i18n: ignore model-facing tool refusal
        "External channel outbound and inbound approvals can only be decided by your owner in "
        "Team Bridge -> Approvals or the Radient Console — this tool cannot approve, "
        "reject, release, or discard external channel approvals.",
        code="not_permitted",
    )


def _error(message: str, code: str = "invalid_request", **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"ok": False, "code": code, "error": message}
    out.update(extra)
    return out


def _failure_text(failure: BaseException) -> str:
    detail = getattr(failure, "detail", None)
    if isinstance(detail, str) and detail.strip():
        return detail.strip()
    message = str(failure).strip()
    return message or type(failure).__name__


def _clean_str(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


_DISALLOWED_TEXT_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})


def _validate_bound_text(
    value: Any,
    *,
    field: str,
    disallow_pipe: bool = False,
) -> tuple[str, dict[str, Any] | None]:
    """Validate and whitespace-normalize a witness-bound string argument (S-5).

    Rejects control characters (including newlines, tabs, C1 controls, bidi
    overrides, and line/paragraph separators) and collapses internal spaces
    identically to ``owner_turn._command`` so the dispatched value matches the
    verified command byte-for-byte.
    """
    if value is None or value == "":
        return "", None
    if not isinstance(value, str):
        return "", _error(
            # i18n: ignore model-facing tool refusal
            f"{field} must be a string; nothing was sent",
            code="invalid_request",
        )
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return "", _error(
            # i18n: ignore model-facing tool refusal
            f"{field} contains invalid Unicode; nothing was sent",
            code="invalid_request",
        )
    if any(unicodedata.category(ch) in _DISALLOWED_TEXT_CATEGORIES for ch in value):
        return "", _error(
            # i18n: ignore model-facing tool refusal
            f"{field} must not contain control characters, newlines, or tabs; nothing was sent",
            code="invalid_request",
        )
    normalized = " ".join(value.split())
    if disallow_pipe and "|" in normalized:
        return "", _error(
            # i18n: ignore model-facing tool refusal
            f"{field} must not contain '|'; nothing was sent",
            code="invalid_request",
        )
    return normalized, None


def _reject_unknown_keys(op: str, args: Mapping[str, Any]) -> dict[str, Any] | None:
    allowed = _OP_ALLOWED_KEYS.get(op, frozenset({"op"}))
    unknown = sorted(str(k) for k in args.keys() if k not in allowed)
    if unknown:
        return _error(
            # i18n: ignore model-facing tool refusal
            f"{op} received unsupported field(s): {', '.join(unknown)}; nothing was sent",
            code="invalid_request",
        )
    return None


def _read_witness(owner_turn: Any, required_text: str) -> Any:
    from local_operator.harness import owner_turn as owner_turn_mod

    if callable(owner_turn):
        try:
            current = owner_turn(required_text)
            if isinstance(current, owner_turn_mod.OwnerTurnWitness):
                if not current.ok or (current.entry_id and current.admission > 0):
                    return current
        except Exception:  # noqa: BLE001 — a failing witness is no witness
            logger.warning("bridge crossing: owner-turn witness raised", exc_info=True)
    return owner_turn_mod.OwnerTurnWitness(False, reason=owner_turn_mod.REASON_UNAVAILABLE)


def _hub_refusal(verb: str, failure: BaseException, fallback_code: str) -> dict[str, Any]:
    code = getattr(failure, "code", None)
    code = code if isinstance(code, str) and code else fallback_code
    status = getattr(failure, "http_status", None)
    refused = _error(
        f"crossing {verb} did not succeed: {_failure_text(failure)}",  # i18n: ignore
        code=code,
    )
    if isinstance(status, int):
        refused["http_status"] = status
    retry_after = getattr(failure, "retry_after_seconds", None)
    if retry_after is None:
        retry_after = getattr(failure, "retry_after", None)
    if isinstance(retry_after, (int, float)) and retry_after > 0:
        refused["retry_after_seconds"] = retry_after
        refused["retry_after"] = retry_after
    details = getattr(failure, "details", None)
    if isinstance(details, Mapping):
        refused["details"] = dict(details)
    return refused


def _remember_external_channels(runtime: Any, rows: Any) -> None:
    store = getattr(runtime, "external_conversation_ids", None)
    if not isinstance(store, set) or not isinstance(rows, list):
        return
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        cid = row.get("id") or row.get("conversation_id")
        if isinstance(cid, str) and _CONVERSATION_ID_RE.fullmatch(cid):
            store.add(cid)


def _mark_runtime_external_read(runtime: Any) -> None:
    if hasattr(runtime, "run_external_read_tainted"):
        runtime.run_external_read_tainted = True


class _CrossingDispatchRefused(Exception):
    def __init__(self, message: str, code: str, reason: str) -> None:
        super().__init__(message)
        self.code = code
        self.reason = reason


def _make_owner_pre_http_guard(
    *,
    runtime: Any,
    client: Any,
    owner: Any,
    tenant_id: str,
    session_id: str,
    config_dir: Any,
    owner_turn: Any,
    required_text: str,
    witness: Any,
    op: str,
) -> Any:
    from local_operator.harness import owner_turn as owner_turn_mod

    from .host import admission_refusal, owner_fence_refusal

    def pre_http_guard() -> None:
        if (
            runtime.client is not client
            or runtime.owner is not owner
            or client.base_url != owner.canonical_base_url
            or runtime.tenant_id != tenant_id
            or runtime.session_id != session_id
            or runtime.config_dir != config_dir
        ):
            raise _CrossingDispatchRefused(
                "the bound external channel route changed",  # i18n: ignore
                "owner_changed",
                "owner_changed",
            )
        policy_read = op == _POLICY_GET
        refusal = owner_fence_refusal(runtime) or admission_refusal(runtime, is_read=policy_read)
        if refusal is not None:
            raise _CrossingDispatchRefused(refusal["error"], refusal["code"], refusal["code"])
        if op in (_POLICY_GET, _POLICY_UPDATE) and not crossing_enabled_for_runtime(runtime):
            raise _CrossingDispatchRefused(
                "External channels are not enabled", "feature_off", "feature_off"  # i18n: ignore
            )
        if policy_read:
            return
        current = _read_witness(owner_turn, required_text)
        if current != witness:
            reason = current.reason if not current.ok else owner_turn_mod.REASON_SUPERSEDED
            raise _CrossingDispatchRefused(
                # i18n: ignore model-facing tool refusal
                "the captured operator command no longer authorizes this action "
                f"(reason: {reason})",
                OWNER_CONFIRMATION_REQUIRED,
                reason,
            )

    return pre_http_guard


async def execute_crossing_op(
    runtime: Any,
    args: Mapping[str, Any],
    owner_turn: Any,
) -> dict[str, Any]:
    """Execute one Team Bridge Crossing operation on the native ``bridge`` tool."""
    from .host import admission_refusal, admit_soon, owner_fence_refusal

    op = str(args.get("op") or "")
    if op in CROSSING_HUMAN_ONLY_OPS:
        return crossing_human_only_refusal(op)
    if op not in CROSSING_OPS:
        return _error(f"unknown crossing op {op!r}", code="invalid_request")

    # Strict owner fence runs first on every Crossing op (read and write):
    # only the enrolled owner's bound runtime may inspect or mutate Crossing state.
    fence = owner_fence_refusal(runtime)
    if fence is not None:
        return _error(fence["error"], code=fence["code"])

    unknown_err = _reject_unknown_keys(op, args)
    if unknown_err is not None:
        return unknown_err

    if op == "crossing_list":
        return await _crossing_list(runtime, args)

    return await _crossing_action(runtime, op, args, owner_turn, admission_refusal, admit_soon)


async def _crossing_list(runtime: Any, args: Mapping[str, Any]) -> dict[str, Any]:
    from .host import admission_refusal, admit_soon

    scope = _clean_str(args.get("scope")) or "all"
    if scope not in _CROSSING_LIST_SCOPES:
        return _error(
            "crossing_list scope must be one of: all, requests, channels",  # i18n: ignore
            code="invalid_request",
        )
    direction = _clean_str(args.get("direction")) or "all"
    if direction not in CROSSING_REQUEST_DIRECTIONS:
        return _error(
            "crossing_list direction must be one of: all, incoming, outgoing",  # i18n: ignore
            code="invalid_request",
        )
    status = _clean_str(args.get("status")) or None
    req_status: str | None = None
    ch_status: str | None = None
    if status is not None:
        if scope == "requests":
            if status not in CROSSING_REQUEST_STATUSES:
                return _error(
                    # i18n: ignore model-facing tool refusal
                    f"crossing_list request status must be one of: "
                    f"{', '.join(CROSSING_REQUEST_STATUSES)}",
                    code="invalid_request",
                )
            req_status = status
        elif scope == "channels":
            if status not in CROSSING_CHANNEL_STATUSES:
                return _error(
                    # i18n: ignore model-facing tool refusal
                    f"crossing_list channel status must be one of: "
                    f"{', '.join(CROSSING_CHANNEL_STATUSES)}",
                    code="invalid_request",
                )
            ch_status = status
        else:
            # scope == "all": request and channel status vocabularies are
            # disjoint on agent-server; route strictly to the matching resource
            # instead of forwarding an unknown status to the other endpoint (M2).
            if status in CROSSING_REQUEST_STATUSES:
                req_status = status
            elif status in CROSSING_CHANNEL_STATUSES:
                ch_status = status
            else:
                return _error(
                    # i18n: ignore model-facing tool refusal
                    "crossing_list status must be a valid request status "
                    f"({', '.join(CROSSING_REQUEST_STATUSES)}) or channel status "
                    f"({', '.join(CROSSING_CHANNEL_STATUSES)})",
                    code="invalid_request",
                )
    raw_limit = args.get("limit", 50)
    if (
        isinstance(raw_limit, bool)
        or not isinstance(raw_limit, int)
        or not 1 <= raw_limit <= _CROSSING_LIST_LIMIT
    ):
        return _error(
            "crossing_list limit must be an integer between 1 and 100",  # i18n: ignore
            code="invalid_request",
        )

    refusal = admission_refusal(runtime, is_read=True)
    if refusal is not None:
        admit_soon(runtime)
        return _error(refusal["error"], code=refusal["code"])

    expected_account_id = str(getattr(runtime.owner, "account_id", "") or "") or None
    payload: dict[str, Any] = {"scope": scope}
    try:
        if scope in ("all", "requests"):
            req_page = await runtime.client.list_crossing_requests(
                direction=direction,
                tenant_id=runtime.tenant_id,
                status=req_status,
                limit=raw_limit,
                expected_account_id=expected_account_id,
            )
            payload["requests"] = (
                req_page.get("requests", req_page) if isinstance(req_page, Mapping) else req_page
            )
            if isinstance(req_page, Mapping) and "candidate_tenants" in req_page:
                payload["candidate_tenants"] = req_page["candidate_tenants"]
        if scope in ("all", "channels"):
            ch_page = await runtime.client.list_crossing_channels(
                tenant_id=runtime.tenant_id,
                status=ch_status,
                limit=raw_limit,
                expected_account_id=expected_account_id,
            )
            channels = ch_page.get("channels", ch_page) if isinstance(ch_page, Mapping) else ch_page
            _remember_external_channels(runtime, channels)
            payload["channels"] = channels
    except Exception as failure:
        return _hub_refusal("list", failure, "crossing_list_failed")

    # Cross-tenant org names, requester notes, and channel names/topics are
    # untrusted external data: taint this run immediately so external text
    # cannot drive mutating Crossing ops or privileged owner actions.
    _mark_runtime_external_read(runtime)
    bounded = bound_inline_data_payload(payload)
    return {
        "ok": True,
        "state": "ok",
        EXTERNAL_READ_TAINT_KEY: True,
        "content": f"{BRIDGE_UNTRUSTED_CLAUSE}\n\n{json.dumps(bounded, ensure_ascii=False)}",
    }


def _named_policy_target(page: Any, tenant_id: str, name: str, org: str) -> tuple[str, str] | None:
    """Resolve only from the current, owner-pinned hub view, never chat or cached labels."""
    if not isinstance(page, Mapping) or set(page) != {"channels"}:
        return None
    channels = page["channels"]
    # A full page cannot prove uniqueness; require stable IDs rather than guess.
    if not isinstance(channels, list) or len(channels) >= _CROSSING_LIST_LIMIT:
        return None

    def unique(rows: Any, field: str, label: str) -> Mapping[str, Any] | None:
        if not isinstance(rows, list):
            return None
        matched = None
        folded = unicodedata.normalize("NFKC", label).casefold()
        for row in rows:
            if not isinstance(row, Mapping):
                return None
            value = row.get(field)
            if not isinstance(value, str) or not value.strip():
                return None  # missing label could conceal a duplicate
            # Equivalent spellings can veto a match, never authorize one.
            if unicodedata.normalize("NFKC", " ".join(value.split())).casefold() == folded:
                if matched is not None or value != label:
                    return None
                matched = row
        return matched

    channel = unique(channels, "local_name", name)
    if channel is None or channel.get("tenant_id") != tenant_id or channel.get("status") != "open":
        return None
    partner = unique(channel.get("connected_tenants"), "tenant_name", org)
    if partner is None or partner.get("is_self") is not False or partner.get("status") != "active":
        return None
    cid, pid = channel.get("id"), partner.get("tenant_id")
    if (
        not isinstance(cid, str)
        or not _CONVERSATION_ID_RE.fullmatch(cid)
        or not isinstance(pid, str)
        or not _TENANT_ID_RE.fullmatch(pid)
        or pid == tenant_id
    ):
        return None
    return cid, pid


async def _credential_policy(
    runtime: Any,
    op: str,
    target: dict[str, Any],
    client: Any,
    tenant_id: str,
    expected_account_id: str | None,
    pre_http_guard: Any,
) -> dict[str, Any]:
    # The internal identity lookup is never presented to the model. Like
    # disconnect, bind only the exact IDs and recheck authority before PATCH.
    # Both policy receipts include a counterparty's effective decision: taint
    # even malformed replies and failures before returning control to the agent.
    auth = dict(
        tenant_id=tenant_id, expected_account_id=expected_account_id, pre_http_guard=pre_http_guard
    )
    try:
        if "name" in target:
            page = await client.list_crossing_channels(
                status="open", limit=_CROSSING_LIST_LIMIT, **auth
            )
            ids = _named_policy_target(page, tenant_id, target["name"], target["org_name"])
            if ids is None:
                return _error(
                    # i18n: ignore model-facing tool refusal
                    "Cannot verify one active channel and partner. Check crossing_list and use "
                    "their exact IDs in a fresh turn. No policy was changed.",
                    code="target_mismatch",
                    external_read_taint=True,
                )
            channel_id, partner = ids
        else:
            channel_id, partner = target["channel_id"], target["partner_tenant_id"]
        if op == _POLICY_GET:
            result = await client.get_crossing_credential_policy(
                channel_id, partner_tenant_id=partner, **auth
            )
        else:
            result = await client.update_crossing_credential_policy(
                channel_id,
                partner_tenant_id=partner,
                direction=target["direction"],
                mode=target["mode"],
                **auth,
            )
    except _CrossingDispatchRefused as failure:
        return _error(
            str(failure), code=failure.code, reason=failure.reason, external_read_taint=True
        )
    except Exception as failure:
        refusal = _hub_refusal("credential policy", failure, f"{op}_failed")
        refusal[EXTERNAL_READ_TAINT_KEY] = True
        return refusal
    finally:
        _mark_runtime_external_read(runtime)

    # Do not report a grant from a generic 2xx, a different target, a stale
    # local choice, or a mode more permissive than this organization allows.
    policy = {"conversation_id": channel_id, "tenant_id": tenant_id, "partner_tenant_id": partner}
    invalid = _error(
        # i18n: ignore model-facing tool refusal
        "Unverified credential policy response. Recheck the exact target before proceeding.",
        code="bridge_invalid_response",
        external_read_taint=True,
    )
    if not isinstance(result, Mapping) or any(result.get(k) != v for k, v in policy.items()):
        return invalid
    modes = CROSSING_CREDENTIAL_MODES
    for direction in CROSSING_CREDENTIAL_DIRECTIONS:
        key = f"{direction}_mode"
        local, effective = result.get(key), result.get(f"effective_{key}")
        if (
            local not in modes
            or effective not in modes
            or modes.index(effective) > modes.index(local)
        ):
            return invalid
        if direction == target.get("direction") and local != target["mode"]:
            return invalid
        policy[key], policy[f"effective_{key}"] = local, effective
    _remember_external_channels(runtime, [policy])
    return {
        "ok": True,
        "state": "ok" if op == _POLICY_GET else "updated",
        EXTERNAL_READ_TAINT_KEY: True,
        "content": f"{BRIDGE_UNTRUSTED_CLAUSE}\n\n" + json.dumps({"credential_policy": policy}),
    }


async def _crossing_action(
    runtime: Any,
    op: str,
    args: Mapping[str, Any],
    owner_turn: Any,
    admission_refusal: Any,
    admit_soon: Any,
) -> dict[str, Any]:
    # 1. Validate arguments & build the exact target-bound command string.
    required_text = ""
    fallback_required_text = ""
    command_hint = ""
    validated: dict[str, Any] = {}

    if op in (_POLICY_GET, _POLICY_UPDATE):
        if not crossing_enabled_for_runtime(runtime):
            return _error("External channels are not enabled", code="feature_off")  # i18n: ignore
        # The caller cannot select another local org, even for a multi-org account.
        # Never let a model-provided ID silently qualify a non-unique human name.
        if "name" in args or "org_name" in args:
            for field in ("name", "org_name"):
                label, err = _validate_bound_text(args.get(field), field=field)
                if err is not None:
                    return err
                if not label or "#" in label or "channel_id" in args or "partner_tenant_id" in args:
                    return _error(
                        # i18n: ignore model-facing tool refusal
                        "Use name (without #) and org_name, or channel_id and partner_tenant_id."
                    )
                if sec := secret_guard.refuse_secret_in(op, label):
                    return sec
                validated[field] = label
            target = f"{validated['org_name']} in #{validated['name']}"
        else:
            channel_id = _clean_str(args.get("channel_id"))
            partner = _clean_str(args.get("partner_tenant_id"))
            if (
                not _CONVERSATION_ID_RE.fullmatch(channel_id)
                or not _TENANT_ID_RE.fullmatch(partner)
                or partner == runtime.tenant_id
            ):
                return _error(
                    # i18n: ignore model-facing tool refusal
                    "Credential policy needs channel_id and a different partner_tenant_id."
                )
            if sec := secret_guard.refuse_secret_in(op, partner):
                return sec
            validated.update(channel_id=channel_id, partner_tenant_id=partner)
            target = f"tenant {partner} in {channel_id}"
        if op == _POLICY_UPDATE:
            direction, mode = args.get("direction"), args.get("mode")
            if (
                direction not in CROSSING_CREDENTIAL_DIRECTIONS
                or mode not in CROSSING_CREDENTIAL_MODES
            ):
                return _error(
                    # i18n: ignore model-facing tool refusal
                    "Specify inbound or outbound and one credential mode: off, use or export."
                )
            validated.update(direction=direction, mode=mode)
            required_text = f"set {direction} credential sharing with {target} to {mode}"
            command_hint = f"'{required_text}'"

    elif op == "crossing_request":
        mode = _clean_str(args.get("mode")) or "new_channel"
        if mode not in CROSSING_REQUEST_MODES:
            return _error(
                # i18n: ignore model-facing tool refusal
                "crossing_request mode must be 'new_channel' or 'existing_channel'",
                code="invalid_request",
            )
        email = _clean_str(args.get("target_email")).lower()
        if not email or len(email) > 320 or _EMAIL_RE.fullmatch(email) is None:
            return _error(
                # i18n: ignore model-facing tool refusal
                "crossing_request needs a valid target_email; nothing was sent",
                code="invalid_request",
            )
        name, err = _validate_bound_text(args.get("name"), field="name", disallow_pipe=True)
        if err is not None:
            return err
        topic, err = _validate_bound_text(args.get("topic"), field="topic", disallow_pipe=True)
        if err is not None:
            return err
        note, err = _validate_bound_text(args.get("note"), field="note", disallow_pipe=True)
        if err is not None:
            return err
        channel_id = _clean_str(args.get("channel_id"))
        for field_val in (email, name, topic, note):
            if field_val:
                sec = secret_guard.refuse_secret_in(op, field_val)
                if sec is not None:
                    return sec
        if mode == "new_channel":
            if not name:
                return _error(
                    # i18n: ignore model-facing tool refusal
                    "crossing_request (mode='new_channel') needs a proposed channel name; "
                    "nothing was sent",
                    code="invalid_request",
                )
            if channel_id:
                return _error(
                    # i18n: ignore model-facing tool refusal
                    "crossing_request with mode='new_channel' must not include channel_id",
                    code="invalid_request",
                )
            req_parts = [f"crossing request {email} {name}"]
            if topic:
                req_parts.append(f"topic: {topic}")
            if note:
                req_parts.append(f"note: {note}")
            required_text = " | ".join(req_parts)
            command_hint = f"'{required_text}'"
        else:
            if name or topic:
                return _error(
                    # i18n: ignore model-facing tool refusal
                    "crossing_request with mode='existing_channel' must not include name or topic",
                    code="invalid_request",
                )
            if not channel_id or _CONVERSATION_ID_RE.fullmatch(channel_id) is None:
                return _error(
                    # i18n: ignore model-facing tool refusal
                    "crossing_request (mode='existing_channel') needs a valid channel_id "
                    "(bcv_...); nothing was sent",
                    code="invalid_request",
                )
            req_parts = [f"crossing invite {email} to {channel_id}"]
            if note:
                req_parts.append(f"note: {note}")
            required_text = " | ".join(req_parts)
            command_hint = f"'{required_text}'"
        validated = {
            "mode": mode,
            "target_email": email,
            "name": name,
            "channel_id": channel_id,
            "topic": topic,
            "note": note,
        }

    elif op == "crossing_accept":
        request_id = _clean_str(args.get("request_id"))
        if not request_id or _REQUEST_ID_RE.fullmatch(request_id) is None:
            return _error(
                # i18n: ignore model-facing tool refusal
                "crossing_accept needs a valid request_id (bcr_...); nothing was sent",
                code="invalid_request",
            )
        explicit_tenant = _clean_str(args.get("tenant_id"))
        if explicit_tenant and _TENANT_ID_RE.fullmatch(explicit_tenant) is None:
            return _error(
                "crossing_accept tenant_id is malformed; nothing was sent",  # i18n: ignore
                code="invalid_request",
            )
        channel_name, err = _validate_bound_text(args.get("name"), field="name")
        if err is not None:
            return err
        if channel_name:
            sec = secret_guard.refuse_secret_in(op, channel_name)
            if sec is not None:
                return sec
        target_tenant = explicit_tenant or runtime.tenant_id
        if not target_tenant:
            return _error(
                "crossing_accept requires a target tenant_id; nothing was sent",  # i18n: ignore
                code="invalid_request",
            )
        # When explicit_tenant is given, verify the explicit `into <tenant>` form
        # first; if explicit_tenant equals runtime.tenant_id, also allow the
        # implicit-tenant command so operators typing either spelling succeed (M4).
        if explicit_tenant:
            parts = ["crossing accept", request_id, f"into {explicit_tenant}"]
            if channel_name:
                parts.append(f"as {channel_name}")
            required_text = " ".join(parts)
            if explicit_tenant == runtime.tenant_id:
                implicit_parts = ["crossing accept", request_id]
                if channel_name:
                    implicit_parts.append(f"as {channel_name}")
                fallback_required_text = " ".join(implicit_parts)
        else:
            parts = ["crossing accept", request_id]
            if channel_name:
                parts.append(f"as {channel_name}")
            required_text = " ".join(parts)
        command_hint = f"'{required_text}'"
        validated = {
            "request_id": request_id,
            "tenant_id": target_tenant,
            "channel_name": channel_name,
        }

    elif op == "crossing_decline":
        request_id = _clean_str(args.get("request_id"))
        if not request_id or _REQUEST_ID_RE.fullmatch(request_id) is None:
            return _error(
                # i18n: ignore model-facing tool refusal
                "crossing_decline needs a valid request_id (bcr_...); nothing was sent",
                code="invalid_request",
            )
        raw_tenant = args.get("tenant_id")
        if raw_tenant is not None and not isinstance(raw_tenant, str):
            return _error(
                # i18n: ignore model-facing tool refusal
                "crossing_decline tenant_id is malformed; nothing was sent",
                code="invalid_request",
            )
        explicit_tenant = _clean_str(raw_tenant)
        if explicit_tenant and _TENANT_ID_RE.fullmatch(explicit_tenant) is None:
            return _error(
                # i18n: ignore model-facing tool refusal
                "crossing_decline tenant_id is malformed; nothing was sent",
                code="invalid_request",
            )
        if explicit_tenant:
            required_text = f"crossing decline {request_id} for {explicit_tenant}"
        else:
            required_text = f"crossing decline {request_id}"
        command_hint = f"'{required_text}'"
        validated = {"request_id": request_id, "tenant_id": explicit_tenant or None}

    elif op == "crossing_withdraw":
        request_id = _clean_str(args.get("request_id"))
        if not request_id or _REQUEST_ID_RE.fullmatch(request_id) is None:
            return _error(
                # i18n: ignore model-facing tool refusal
                "crossing_withdraw needs a valid request_id (bcr_...); nothing was sent",
                code="invalid_request",
            )
        required_text = f"crossing withdraw {request_id}"
        command_hint = f"'{required_text}'"
        validated = {"request_id": request_id}

    elif op == "crossing_rename":
        channel_id = _clean_str(args.get("channel_id"))
        name, err = _validate_bound_text(args.get("name"), field="name")
        if err is not None:
            return err
        if not channel_id or _CONVERSATION_ID_RE.fullmatch(channel_id) is None:
            return _error(
                # i18n: ignore model-facing tool refusal
                "crossing_rename needs a valid channel_id (bcv_...); nothing was sent",
                code="invalid_request",
            )
        if not name:
            return _error(
                # i18n: ignore model-facing tool refusal
                "crossing_rename needs the new local channel name; nothing was sent",
                code="invalid_request",
            )
        sec = secret_guard.refuse_secret_in(op, name)
        if sec is not None:
            return sec
        required_text = f"crossing rename {channel_id} to {name}"
        command_hint = f"'{required_text}'"
        validated = {"channel_id": channel_id, "name": name}

    elif op == "crossing_disconnect":
        channel_id = _clean_str(args.get("channel_id"))
        if not channel_id or _CONVERSATION_ID_RE.fullmatch(channel_id) is None:
            return _error(
                # i18n: ignore model-facing tool refusal
                "crossing_disconnect needs a valid channel_id (bcv_...); nothing was sent",
                code="invalid_request",
            )
        channel_name, err = _validate_bound_text(args.get("name"), field="name")
        if err is not None:
            return err
        org_name, err = _validate_bound_text(args.get("org_name"), field="org_name")
        if err is not None:
            return err
        explicit_target_tenant = _clean_str(args.get("tenant_id"))
        if explicit_target_tenant and _TENANT_ID_RE.fullmatch(explicit_target_tenant) is None:
            return _error(
                # i18n: ignore model-facing tool refusal
                "crossing_disconnect tenant_id is malformed; nothing was sent",
                code="invalid_request",
            )
        if org_name and channel_name:
            return _error(
                # i18n: ignore model-facing tool refusal
                "crossing_disconnect takes either 'name' (to disconnect your own org) or "
                "'org_name' (for a Host admin disconnecting an external org), not both",
                code="invalid_request",
            )
        if org_name:
            sec = secret_guard.refuse_secret_in(op, org_name)
            if sec is not None:
                return sec
            if explicit_target_tenant:
                required_text = (
                    f"crossing disconnect org {org_name} ({explicit_target_tenant}) "
                    f"from {channel_id}"
                )
            else:
                required_text = f"crossing disconnect org {org_name} from {channel_id}"
            command_hint = f"'{required_text}'"
            validated = {
                "channel_id": channel_id,
                "mode": "host_org",
                "org_name": org_name,
                "target_tenant_id": explicit_target_tenant,
            }
        else:
            if not channel_name:
                return _error(
                    # i18n: ignore model-facing tool refusal
                    "crossing_disconnect needs 'name' (exact channel name to disconnect your "
                    "own org) or 'org_name' (Host disconnecting an external org); nothing was sent",
                    code="invalid_request",
                )
            if explicit_target_tenant and explicit_target_tenant != runtime.tenant_id:
                return _error(
                    # i18n: ignore model-facing tool refusal
                    "disconnecting another organization requires 'org_name' matching that "
                    "organization; nothing was sent",
                    code="invalid_request",
                )
            sec = secret_guard.refuse_secret_in(op, channel_name)
            if sec is not None:
                return sec
            required_text = f"crossing disconnect {channel_id} {channel_name}"
            command_hint = f"'{required_text}'"
            validated = {
                "channel_id": channel_id,
                "mode": "self",
                "channel_name": channel_name,
            }

    # 2. Verify exact target-bound operator-turn witness (blocks subagents,
    # agent-opened sessions, peer/bridge triggers, AND external-read tainted runs).
    matched_required_text = required_text
    policy_read = op == _POLICY_GET
    witness = None
    if not policy_read:
        witness = _read_witness(owner_turn, required_text)
        if not witness.ok and fallback_required_text:
            alt_witness = _read_witness(owner_turn, fallback_required_text)
            if alt_witness.ok:
                witness = alt_witness
                matched_required_text = fallback_required_text
        if not witness.ok:
            return _error(
                # i18n: ignore model-facing tool refusal
                f"{op} acts as your owner and runs only when your operator typed this exact "
                "command in this session's current turn (with no untrusted or external-channel "
                f"reads in the same run): {command_hint} (optional leading 'please'). "
                "Ask the operator to confirm in a fresh turn. Nothing was sent "
                f"(reason: {witness.reason})",
                code=OWNER_CONFIRMATION_REQUIRED,
                reason=witness.reason,
            )

    # 3. Admission check.
    refusal = admission_refusal(runtime, is_read=policy_read)
    if refusal is not None:
        admit_soon(runtime)
        return _error(refusal["error"], code=refusal["code"])

    client, owner, tenant_id = runtime.client, runtime.owner, runtime.tenant_id
    expected_account_id = str(getattr(owner, "account_id", "") or "") or None
    pre_http_guard = _make_owner_pre_http_guard(
        runtime=runtime,
        client=client,
        owner=owner,
        tenant_id=tenant_id,
        session_id=runtime.session_id,
        config_dir=runtime.config_dir,
        owner_turn=owner_turn,
        required_text=matched_required_text,
        witness=witness,
        op=op,
    )

    try:
        if op in (_POLICY_GET, _POLICY_UPDATE):
            return await _credential_policy(
                runtime, op, validated, client, tenant_id, expected_account_id, pre_http_guard
            )

        if op == "crossing_request":
            result = await client.create_crossing_request(
                mode=validated["mode"],
                target_email=validated["target_email"],
                tenant_id=tenant_id,
                conversation_id=validated["channel_id"] or None,
                proposed_channel_name=validated["name"] or None,
                proposed_topic=validated["topic"] or None,
                note=validated["note"] or None,
                expected_account_id=expected_account_id,
                pre_http_guard=pre_http_guard,
            )
            req_nested = result.get("request") if isinstance(result, Mapping) else None
            req_view: Mapping[str, Any] = (
                req_nested
                if isinstance(req_nested, Mapping)
                else (result if isinstance(result, Mapping) else {})
            )
            req_id = str(req_view.get("id") or "")
            summary = {
                "id": req_id,
                "mode": validated["mode"],
                "status": str(req_view.get("status") or "pending"),
                **({"conversation_id": validated["channel_id"]} if validated["channel_id"] else {}),
            }
            return {
                "ok": True,
                "state": "requested",
                "receipt_stage": "crossing_requested",
                "request_id": req_id,
                "content": json.dumps(summary, ensure_ascii=False),
            }

        if op == "crossing_accept":
            result = await client.accept_crossing_request(
                validated["request_id"],
                tenant_id=validated["tenant_id"],
                channel_name=validated["channel_name"] or None,
                expected_account_id=expected_account_id,
                pre_http_guard=pre_http_guard,
            )
            cid = ""
            if isinstance(result, Mapping):
                conv = result.get("conversation")
                raw_cid = (conv.get("id") if isinstance(conv, Mapping) else None) or result.get(
                    "conversation_id"
                )
                if isinstance(raw_cid, str) and _CONVERSATION_ID_RE.fullmatch(raw_cid):
                    cid = raw_cid
                    store = getattr(runtime, "external_conversation_ids", None)
                    if isinstance(store, set):
                        store.add(cid)
            # Accepting joins an external channel whose metadata (counterparty org
            # name, topic, members) is cross-tenant data: taint this run.
            _mark_runtime_external_read(runtime)
            return {
                "ok": True,
                "state": "accepted",
                "request_id": validated["request_id"],
                **({"conversation_id": cid} if cid else {}),
                EXTERNAL_READ_TAINT_KEY: True,
                "content": (
                    f"{BRIDGE_UNTRUSTED_CLAUSE}\n\n"
                    f"{json.dumps(bound_inline_data_payload(result), ensure_ascii=False)}"
                ),
            }

        if op == "crossing_decline":
            decline_tenant_id = validated["tenant_id"]
            result = await client.decline_crossing_request(
                validated["request_id"],
                tenant_id=decline_tenant_id,
                expected_account_id=expected_account_id,
                pre_http_guard=pre_http_guard,
            )
            req_nested = result.get("request") if isinstance(result, Mapping) else None
            req_view: Mapping[str, Any] = (
                req_nested
                if isinstance(req_nested, Mapping)
                else (result if isinstance(result, Mapping) else {})
            )
            raw_status = req_view.get("status")
            declined_status = (
                raw_status
                if isinstance(raw_status, str) and raw_status in CROSSING_REQUEST_STATUSES
                else "declined"
            )
            summary: dict[str, Any] = {
                "request_id": validated["request_id"],
                "status": declined_status,
            }
            if decline_tenant_id:
                summary["tenant_id"] = decline_tenant_id
            return {
                "ok": True,
                "state": "declined",
                "receipt_stage": "crossing_declined",
                "request_id": validated["request_id"],
                **({"tenant_id": decline_tenant_id} if decline_tenant_id else {}),
                "content": json.dumps(summary, ensure_ascii=False),
            }

        if op == "crossing_withdraw":
            result = await client.withdraw_crossing_request(
                validated["request_id"],
                tenant_id=tenant_id,
                expected_account_id=expected_account_id,
                pre_http_guard=pre_http_guard,
            )
            return {
                "ok": True,
                "state": "withdrawn",
                "receipt_stage": "crossing_withdrawn",
                "request_id": validated["request_id"],
                "content": json.dumps(
                    {"request_id": validated["request_id"], "status": "withdrawn"},
                    ensure_ascii=False,
                ),
            }

        if op == "crossing_rename":
            result = await client.update_crossing_channel(
                validated["channel_id"],
                tenant_id=tenant_id,
                local_name=validated["name"],
                expected_account_id=expected_account_id,
                pre_http_guard=pre_http_guard,
            )
            return {
                "ok": True,
                "state": "renamed",
                "receipt_stage": "crossing_renamed",
                "conversation_id": validated["channel_id"],
                "name": validated["name"],
                "content": json.dumps(
                    {"conversation_id": validated["channel_id"], "local_name": validated["name"]},
                    ensure_ascii=False,
                ),
            }

        # op == "crossing_disconnect": verify exact target channel/org before mutating.
        channel_id = validated["channel_id"]
        pre_http_guard()
        channel_view = await client.get_crossing_channel(
            channel_id,
            tenant_id=tenant_id,
            expected_account_id=expected_account_id,
            pre_http_guard=pre_http_guard,
        )
        nested_ch = channel_view.get("channel") if isinstance(channel_view, Mapping) else None
        nested_conv = (
            channel_view.get("conversation") if isinstance(channel_view, Mapping) else None
        )
        view: Mapping[str, Any] = (
            nested_ch
            if isinstance(nested_ch, Mapping)
            else (
                nested_conv
                if isinstance(nested_conv, Mapping)
                else (channel_view if isinstance(channel_view, Mapping) else {})
            )
        )
        target_tenant_id: str | None = None
        if validated["mode"] == "self":
            expected_name = validated["channel_name"].lstrip("#").strip()
            actual_names = {
                str(view.get(key) or "").lstrip("#").strip()
                for key in ("name", "local_name")
                if isinstance(view.get(key), str) and str(view.get(key)).strip()
            }
            if expected_name not in actual_names:
                return _error(
                    f"channel {channel_id} does not match the named channel "  # i18n: ignore
                    f"'{validated['channel_name']}'; nothing was disconnected",
                    code="target_mismatch",
                )
        else:
            org_name = validated["org_name"]
            explicit_tid = validated["target_tenant_id"]
            connected = view.get("connected_tenants")
            matches: list[str] = []
            if isinstance(connected, list):
                for entry in connected:
                    if not isinstance(entry, Mapping):
                        continue
                    if entry.get("is_self") is True:
                        continue
                    if entry.get("status") == "disconnected":
                        continue
                    tid = str(entry.get("tenant_id") or "")
                    tname = " ".join(str(entry.get("tenant_name") or "").split())
                    if not tid or tname != org_name:
                        continue
                    if explicit_tid and tid != explicit_tid:
                        continue
                    matches.append(tid)
            if len(matches) == 0:
                return _error(
                    # i18n: ignore model-facing tool refusal
                    f"external organization '{org_name}' is not connected to {channel_id}; "
                    "nothing was disconnected",
                    code="target_mismatch",
                )
            if len(matches) > 1:
                return _error(
                    # i18n: ignore model-facing tool refusal
                    f"multiple connected organizations match '{org_name}' on {channel_id}; "
                    "specify tenant_id to disambiguate. Nothing was disconnected",
                    code="org_ambiguous",
                )
            target_tenant_id = matches[0]

        result = await client.disconnect_crossing_channel(
            channel_id,
            tenant_id=tenant_id,
            target_tenant_id=target_tenant_id,
            expected_account_id=expected_account_id,
            pre_http_guard=pre_http_guard,
        )
        return {
            "ok": True,
            "state": "disconnected",
            "receipt_stage": "crossing_disconnected",
            "conversation_id": channel_id,
            **({"target_tenant_id": target_tenant_id} if target_tenant_id else {}),
            "content": json.dumps(
                {
                    "conversation_id": channel_id,
                    "status": "disconnected",
                    **({"target_tenant_id": target_tenant_id} if target_tenant_id else {}),
                },
                ensure_ascii=False,
            ),
        }
    except _CrossingDispatchRefused as failure:
        return _error(str(failure), code=failure.code, reason=failure.reason)
    except Exception as failure:
        return _hub_refusal(op.removeprefix("crossing_"), failure, f"{op}_failed")


__all__ = [
    "CROSSING_HUMAN_ONLY_OPS",
    "CROSSING_MUTATING_OPS",
    "CROSSING_OPS",
    "CROSSING_READ_OPS",
    "crossing_enabled_for_runtime",
    "crossing_human_only_refusal",
    "execute_crossing_op",
    "extend_bridge_crossing_schema",
]
