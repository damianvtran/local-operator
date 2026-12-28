"""Radient Cloud compute tiers (`cheap`/`fast`) and refusal code → copy mapping.

Locked by the approved Radient Cloud RFC §7.4 and §5:
- ``compute_mode`` is exactly ``"cheap"`` or ``"fast"`` (unknown is a 400, never a
  silent default).
- ``Cheaper`` maps to target pool ``"spot"``; ``Faster`` maps to ``"on_demand"``.
  Server ``observed_pool`` on summaries is already the canonical pool name
  (``"spot"``/``"on_demand"``), never the raw ECS ``FARGATE_SPOT``/``FARGATE``
  string.
- Labels `Cheaper`/`Faster` and brand `Radient Cloud` are locked RFC §7.4 copy;
  the `ui.chat.cloud_session.*` desktop keys live in `local-operator-ui`'s own
  catalogue (RFC §7.4 binding placement rule), so core code never writes those
  keys into core's `local_operator` i18n directory.
- Refusals map `code` → desktop key suffix + remedy suffix deterministically and
  NEVER render a raw server ``code`` or ``message`` (§7.4 L470/L570).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

#: User-facing cloud compute modes in the server's enum order (`cheap`, `fast`).
CLOUD_COMPUTE_MODES: tuple[str, ...] = ("cheap", "fast")

#: Canonical target pools per mode (§1/§5 `compute_modes` table).
MODE_TO_POOL: dict[str, str] = {"cheap": "spot", "fast": "on_demand"}
POOL_TO_MODE: dict[str, str] = {"spot": "cheap", "on_demand": "fast"}

#: Literal ECS `CapacityProviderName` values mapped to canonical pool enums
#: (§3.1 canonical pool enum rule L45).
ECS_CAPACITY_PROVIDER_TO_POOL: dict[str, str] = {
    "FARGATE_SPOT": "spot",
    "FARGATE": "on_demand",
}

#: Default idle timeout seconds from the §5 `/cloud/capacity` table.
MODE_IDLE_TIMEOUT_SECONDS: dict[str, int] = {"cheap": 600, "fast": 1800}

#: Allowed `idle_timeout_seconds` values accepted by `PATCH /cloud/sessions/:sid` (§5).
ALLOWED_IDLE_TIMEOUT_SECONDS: frozenset[int] = frozenset({300, 600, 900, 1800, 3600})

#: Locked English labels (RFC §7.4 `tier.cheaper_title` / `tier.faster_title`).
CLOUD_TIER_LABELS: dict[str, str] = {"cheap": "Cheaper", "fast": "Faster"}

#: Cloud sessions namespace and brand (verbatim in every locale, RFC §7.4).
CLOUD_BRAND = "Radient Cloud"
CLOUD_LOCALITY = "cloud"
CLOUD_HOST_KIND = "radient_cloud"
CLOUD_ROW_ID_PREFIX = "cloud:"
CLOUD_ID_PREFIX = CLOUD_ROW_ID_PREFIX


@dataclass(frozen=True)
class CloudRefusalMapping:
    """How a surface renders one server refusal without ever printing it raw.

    ``refusal_key`` is the desktop suffix relative to ``ui.chat.cloud_session.``
    (e.g. ``"refusal.insufficient_credits"`` or ``"refusal.generic"``).
    ``remedy_key`` is the desktop remedy suffix (``"remedy.add_credits"``,
    ``"remedy.try_again"``, ``"remedy.open_billing"``) or ``None`` when no remedy
    button is offered. ``silent`` means no error banner at all (silent summary
    refetch for `session_running` / user already deleting for `session_deleting`).
    ``honor_retry_after`` tells retry loops to respect `Retry-After`.
    """

    refusal_key: str
    remedy_key: str | None = None
    silent: bool = False
    honor_retry_after: bool = False
    compute_next_wake_hint: bool = False


#: Deterministic `code` → copy mapping from RFC §7.4 L570 (explicit mapping block).
_CLOUD_REFUSAL_BY_CODE: dict[str, CloudRefusalMapping] = {
    "insufficient_credits": CloudRefusalMapping(
        "refusal.insufficient_credits", "remedy.add_credits"
    ),
    "billing_inactive": CloudRefusalMapping("refusal.billing_inactive", "remedy.open_billing"),
    "billing_exhausted_running": CloudRefusalMapping(
        "refusal.billing_exhausted_running", "remedy.add_credits"
    ),
    "preview_not_enabled": CloudRefusalMapping("refusal.preview_not_enabled", None),
    "attestation_unavailable": CloudRefusalMapping(
        "refusal.attestation_unavailable", "remedy.try_again"
    ),
    "not_configured": CloudRefusalMapping("refusal.not_configured", "remedy.try_again"),
    "capacity_unavailable": CloudRefusalMapping(
        "refusal.capacity_unavailable", "remedy.try_again", honor_retry_after=True
    ),
    "admission_unavailable": CloudRefusalMapping(
        "refusal.try_again_later", "remedy.try_again", honor_retry_after=True
    ),
    "try_again_later": CloudRefusalMapping(
        "refusal.try_again_later", "remedy.try_again", honor_retry_after=True
    ),
    "run_limit": CloudRefusalMapping("refusal.run_limit", None),
    "invalid_compute_mode": CloudRefusalMapping("refusal.budget_scope", None),
    "invalid_size": CloudRefusalMapping("refusal.budget_scope", None),
    "budget_scope": CloudRefusalMapping("refusal.budget_scope", None),
    "cloud_images_unsupported": CloudRefusalMapping("images.unsupported", None),
    # `409 session_running` on PATCH compute_mode: silent summary refetch and show
    # the `compute.next_wake` hint, never a generic error banner (§7.4 L570).
    "session_running": CloudRefusalMapping(
        "compute.next_wake", None, silent=True, compute_next_wake_hint=True
    ),
    "session_deleting": CloudRefusalMapping("refusal.generic", None, silent=True),
}

_CLOUD_GENERIC = CloudRefusalMapping("refusal.generic", "remedy.try_again")


def canonical_pool(value: str | None) -> str:
    """Normalise an ECS `CapacityProviderName` or pool enum to `spot`/`on_demand`/`""`."""
    if not isinstance(value, str) or not value:
        return ""
    if value in POOL_TO_MODE:
        return value
    return ECS_CAPACITY_PROVIDER_TO_POOL.get(value, "")


def is_valid_compute_mode(value: object) -> bool:
    return isinstance(value, str) and value in CLOUD_COMPUTE_MODES


def tier_label(compute_mode: str) -> str:
    """Locked `Cheaper`/`Faster` label for a valid compute mode."""
    if compute_mode not in CLOUD_TIER_LABELS:
        raise ValueError("compute_mode must be 'cheap' or 'fast'")
    return CLOUD_TIER_LABELS[compute_mode]


def cloud_refusal_mapping(
    code: str | None,
    *,
    status: int | None = None,
    operation: str | None = None,
) -> CloudRefusalMapping:
    """Map a refusal `code` (and fallback `status`) to its locked copy key shape.

    Never returns server prose; an unmapped code always falls back to
    `refusal.generic` (`§7.4` L570). `402` with no recognised code maps to the
    insufficient-credits refusal rather than leaking a raw message.
    """
    if isinstance(code, str) and code:
        mapped = _CLOUD_REFUSAL_BY_CODE.get(code)
        if mapped is not None:
            return mapped
        if code.startswith("attestation_"):
            return _CLOUD_REFUSAL_BY_CODE["attestation_unavailable"]
    if status == 402:
        return _CLOUD_REFUSAL_BY_CODE["insufficient_credits"]
    if status == 403:
        return _CLOUD_REFUSAL_BY_CODE["preview_not_enabled"]
    if status in (503, 429):
        return _CLOUD_REFUSAL_BY_CODE["capacity_unavailable"]
    if status == 409 and operation == "patch_compute_mode":
        return _CLOUD_REFUSAL_BY_CODE["session_running"]
    return _CLOUD_GENERIC


def cloud_refusal_key_for(error: BaseException, *, operation: str | None = None) -> str:
    """Convenience accessor returning only the `ui.chat.cloud_session.` suffix."""
    mapping = cloud_refusal_mapping(
        getattr(error, "code", None), status=getattr(error, "status", None), operation=operation
    )
    return mapping.refusal_key


def redact_cloud_refusal(payload: Any) -> dict[str, Any]:
    """Return the safe wire projection of a refusal for desktop/TUI surfaces.

    Drops raw `message`/`msg`/`detail` prose from the server and keeps only the
    mapped copy key suffix, remedy suffix and retry hint so no caller can paint
    `refusal.message` or `refusal.code` by accident (§7.4 L470).
    """
    code = payload.get("code") if isinstance(payload, dict) else None
    status = payload.get("status") if isinstance(payload, dict) else None
    retry_after = payload.get("retry_after") if isinstance(payload, dict) else None
    mapping = cloud_refusal_mapping(
        code if isinstance(code, str) else None,
        status=status if isinstance(status, int) and not isinstance(status, bool) else None,
    )
    out: dict[str, Any] = {
        "refusal_key": mapping.refusal_key,
        "remedy_key": mapping.remedy_key,
        "silent": mapping.silent,
    }
    if (
        isinstance(retry_after, (int, float))
        and not isinstance(retry_after, bool)
        and retry_after >= 0
    ):
        out["retry_after"] = float(retry_after)
    return out


#: Verbatim locked English copy for refusal/remedy keys (RFC §7.4 3f).
#: Used ONLY as safe fallback text on daemon BFF error bodies (UI renders localized
#: `refusal_key` strings; raw server `message` is never surfaced).
CLOUD_COPY_EN: dict[str, str] = {
    "refusal.insufficient_credits": (
        """Your Radient balance is too low to start this session. Add credits, """
        """then try again. Nothing was started or charged."""
    ),
    "refusal.billing_exhausted_running": (
        """Your Radient balance is too low to continue cloud compute. This """
        """session has been put to sleep. Add credits to wake it."""
    ),
    "refusal.billing_inactive": (
        """Cloud compute is not available on this billing account. Check your """
        """Radient Console billing settings."""
    ),
    "remedy.add_credits": "Add credits",
    "remedy.try_again": "Try again",
    "remedy.open_billing": "Open Radient billing",
    "refusal.preview_not_enabled": "Radient Cloud is not available for your account yet.",
    "refusal.attestation_unavailable": (
        """Radient Cloud cannot start a session right now. Try again in a few """ """minutes."""
    ),
    "refusal.not_configured": (
        """Radient Cloud is temporarily unavailable on this server. Check again """ """shortly."""
    ),
    "refusal.capacity_unavailable": "No cloud machines are free right now. Try again in a few "
    "minutes.",
    "refusal.try_again_later": "Radient Cloud is busy right now. Try again in a few minutes.",
    "refusal.run_limit": (
        """You have reached the limit of {limit} active cloud sessions. Stop one """
        """you no longer need, then try again."""
    ),
    "refusal.budget_scope": (
        """This app could not send a valid start request. Update Local Operator """
        """to the latest version, then try again."""
    ),
    "refusal.generic": "We could not start your session on Radient Cloud. Try again in a moment.",
}


#: TUI status lines for cloud create/list flows (brand `Radient Cloud`, no `!`).
CLOUD_TUI_NOTICES: dict[str, str] = {
    "starting": "Starting on Radient Cloud…",
    "opened": "Opened on Radient Cloud.",
    "empty": "No Radient Cloud sessions yet. Start one with /new cloud [prompt].",
    "sign_in": "Sign in with Radient to run on Radient Cloud.",
    "cheaper_default": "Cheaper",
    "faster": "Faster",
}


def tui_cloud_listing_summary(items: list[Any], *, prefix: str | None = None) -> str:
    """Render compact multi-line summary of account cloud sessions for `/network cloud`."""
    lines: list[str] = []
    if prefix:
        lines.append(prefix)
    lines.append(f"Radient Cloud ({len(items)}):")
    for it in items[:20]:
        sid = getattr(it, "session_id", "") or ""
        title = getattr(it, "title", "") or "Radient Cloud"
        status = getattr(it, "status", "")
        st = getattr(status, "value", status) or "provisioning"
        mode = getattr(it, "compute_mode", "") or "cheap"
        label = (
            CLOUD_TUI_NOTICES["cheaper_default"] if mode == "cheap" else CLOUD_TUI_NOTICES["faster"]
        )
        lines.append(f"  {sid}  {st}  {label}  {title}")
    lines.append("Use /resume <id> or /new cloud [cheap|fast] [prompt] to continue.")
    return "\n".join(lines)
