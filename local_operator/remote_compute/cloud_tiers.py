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

import shutil
import textwrap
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
    "session_deleting": CloudRefusalMapping("refusal.generic", None, silent=True),
}

# Safe non-enum user-facing status words for compact TUI/CLI listings (RFC §7.4 3a/3j):
_CLOUD_STATUS_LABELS: dict[str, str] = {
    "provisioning": "Starting…",
    "reclaiming": "Starting…",
    "running": "Running",
    "hibernating": "Asleep",
    "hibernated": "Asleep",
    "capacity_unavailable": "Unavailable right now",
    "failed": "Stopped",
    "deleting": "Deleting…",
    "deleted": "Deleting…",
}

_RUN_LIMIT_NO_NUMBER = (
    "You have reached the limit of active cloud sessions. "
    "Stop one you no longer need, then try again."
)

_CLOUD_SIGN_IN_TUI = "Sign in with Radient to run on Radient Cloud. Run /login to sign in."
_CLOUD_LISTING_FAILED_TUI = "We could not load your Radient Cloud sessions. Try again in a moment."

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
    if code == "session_running":
        # The `compute.next_wake` settings label belongs ONLY to a compute-mode
        # patch; on chat steer/create or unscoped reads it is a silent summary
        # refresh whose copy (if text is needed) describes a running turn, never
        # the settings label and never session-start `refusal.generic`.
        if operation in ("patch", "patch_compute_mode"):
            return CloudRefusalMapping(
                "compute.next_wake", None, silent=True, compute_next_wake_hint=True
            )
        return CloudRefusalMapping(
            "refusal.session_running", None, silent=True, compute_next_wake_hint=False
        )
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
        # Uncoded/unmapped 409 on compute-mode change (e.g. proxy conflict or turn
        # started mid-patch) is a concurrent-state refusal, never a KeyError/500.
        # Construct the mapping directly: `session_running` is code-scoped above
        # and intentionally absent from `_CLOUD_REFUSAL_BY_CODE`.
        return CloudRefusalMapping(
            "compute.next_wake", None, silent=True, compute_next_wake_hint=True
        )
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
    "images.unsupported": (
        "Image attachments aren't available on Radient Cloud yet. "
        "Remove the image or choose a computer."
    ),
    "compute.next_wake": "Compute speed on next wake",
    "refusal.session_running": (
        "This session is already working on a turn. Try again when it finishes."
    ),
}


def _untitled_label() -> str:
    """Localized untitled conversation title from the existing sidebar key."""
    from local_operator.i18n.keys import tui_session_sidebar as _ss_keys
    from local_operator.i18n.text import tr

    return tr("tui.session_sidebar")(_ss_keys.row_untitled())


def truncate_words(text: str, width: int) -> str:
    """Ellipsize to ``width`` cells at a word boundary, never slicing a word/brand.

    Falls back to a hard character cut only when a single token alone exceeds the
    budget (never mid-way through `Radient Cloud` because it breaks on spaces).
    """
    clean = " ".join(str(text or "").split())
    if width <= 0:
        return ""
    if len(clean) <= width:
        return clean
    if width == 1:
        return "…"
    shortened = textwrap.shorten(clean, width=width, placeholder="…")
    if shortened != "…":
        return shortened
    # Single overlong token: still avoid splitting `Radient Cloud` if present.
    cut = clean[: width - 1]
    brand = CLOUD_BRAND
    bidx = clean.find(brand)
    if bidx != -1 and bidx < width and bidx + len(brand) > width - 1:
        head = clean[:bidx].rstrip()
        return (truncate_words(head, width - 1) if head else brand)[:width] if head else brand
    return cut.rstrip() + "…"


#: TUI status lines for cloud create/list flows (brand `Radient Cloud`, no `!`).
CLOUD_TUI_NOTICES: dict[str, str] = {
    "starting": "Starting on Radient Cloud…",
    "opened": "Opened on Radient Cloud.",
    "empty": "No Radient Cloud sessions yet. Start one with /new cloud [prompt].",
    "sign_in": "Sign in with Radient to run on Radient Cloud.",
    "cheaper_default": "Cheaper",
    "faster": "Faster",
}


def run_limit_message(limit: Any = None) -> str:
    """Locked `refusal.run_limit` text with server `{limit}`, or the number-free form.

    Never falls back to `refusal.generic` ("try again in a moment") for a run limit and
    never renders a literal `{limit}` brace token.
    """
    if isinstance(limit, int) and not isinstance(limit, bool) and 0 < limit < 1_000_000:
        return CLOUD_COPY_EN["refusal.run_limit"].replace("{limit}", str(limit))
    return _RUN_LIMIT_NO_NUMBER


def cloud_status_label(status: Any) -> str:
    """Map wire lifecycle status to a short user-facing label (never raw enum/snake_case)."""
    raw = getattr(status, "value", status)
    key = str(raw or "").strip()
    return _CLOUD_STATUS_LABELS.get(key, "Starting…" if not key else "Running")


def cloud_listing_error_text(exc: BaseException) -> str:
    """Safe listing-failure sentence for TUI/CLI stderr (never raw `code`)."""
    from local_operator.tunnels.errors import LoginRequired

    code = getattr(exc, "code", None)
    status = getattr(exc, "status", None)
    if isinstance(exc, LoginRequired) or status == 401:
        return _CLOUD_SIGN_IN_TUI
    mapping = cloud_refusal_mapping(
        code if isinstance(code, str) else None,
        status=status if isinstance(status, int) and not isinstance(status, bool) else None,
        operation="list",
    )
    if mapping.refusal_key in ("refusal.try_again_later", "refusal.capacity_unavailable"):
        return CLOUD_COPY_EN["refusal.try_again_later"]
    if mapping.refusal_key != "refusal.generic":
        return cloud_refusal_copy_text(exc, operation="list")
    return _CLOUD_LISTING_FAILED_TUI


def cloud_refusal_copy_text(exc: BaseException, *, operation: str | None = None) -> str:
    """Safe mapped English fallback for TUI surfaces that render text notices.

    Maps `code`/`status` through `cloud_refusal_mapping` so viewers never print
    `str(exc)` (HTTP status plumbing) or raw snake_case `exc.code`. Never emits
    `{limit}` braces and never renders server `message` prose.
    """
    from local_operator.tunnels.errors import LoginRequired

    if isinstance(exc, LoginRequired) or getattr(exc, "status", None) == 401:
        return _CLOUD_SIGN_IN_TUI
    code = getattr(exc, "code", None)
    if code == "cloud_images_unsupported":
        return CLOUD_COPY_EN["images.unsupported"]
    status = getattr(exc, "status", None)
    mapping = cloud_refusal_mapping(
        code if isinstance(code, str) else None,
        status=status if isinstance(status, int) and not isinstance(status, bool) else None,
        operation=operation,
    )
    if mapping.refusal_key == "refusal.run_limit":
        text = run_limit_message(getattr(exc, "limit", None))
    elif mapping.refusal_key == "compute.next_wake" and operation not in (
        "patch",
        "patch_compute_mode",
    ):
        text = CLOUD_COPY_EN["refusal.session_running"]
    else:
        text = CLOUD_COPY_EN.get(mapping.refusal_key, CLOUD_COPY_EN["refusal.generic"])
    # Locked RFC §7.4 strings are emitted verbatim: never append a second
    # `Add credits at ...` sentence onto copy that already says `Add credits`.
    # Surfaces that show a billing action render `cloud_refusal_action_hint` as a
    # separate action/link affordance.
    ra = getattr(exc, "retry_after", None)
    if (
        mapping.honor_retry_after
        and isinstance(ra, (int, float))
        and not isinstance(ra, bool)
        and ra > 0
    ):
        import math as _math

        text = f"{text} Retry after {int(_math.ceil(min(ra, 7200)))} s."
    return text


def tui_cloud_listing_summary(
    items: list[Any], *, prefix: str | None = None, width: int | None = None
) -> str:
    """Render aligned account cloud sessions with resumable `cloud:<id>` tokens.

    Column widths are content-sized (`max(width, len(header), max(len(cell)))`),
    and TITLE is ellipsized to the terminal budget so a long status such as
    `Unavailable right now` never pushes rows over the notice wrap width.
    """
    rows: list[tuple[str, str, str, str]] = []
    for it in items[:20]:
        d = it.to_dict() if hasattr(it, "to_dict") else (it if isinstance(it, dict) else {})
        sid = str(d.get("session_id") or getattr(it, "session_id", "") or "")
        cid = sid if sid.startswith("cloud:") else f"cloud:{sid}"
        title = str(d.get("title") or getattr(it, "title", "") or "").strip() or _untitled_label()
        st = cloud_status_label(d.get("status") or getattr(it, "status", ""))
        mode = str(d.get("compute_mode") or getattr(it, "compute_mode", "") or "cheap")
        label = tier_label(mode) if mode in CLOUD_TIER_LABELS else tier_label("cheap")
        rows.append((cid, st, label, title))
    cols = (
        width
        if isinstance(width, int) and not isinstance(width, bool) and width > 0
        else shutil.get_terminal_size((100, 24)).columns
    )
    budget = max(44, min(cols - 4, 90))
    id_w = max([len("ID")] + [len(r[0]) for r in rows])
    st_w = max([len("STATUS")] + [len(r[1]) for r in rows])
    md_w = max([len("MODE")] + [len(r[2]) for r in rows])
    fixed = 2 + id_w + 2 + st_w + 2 + md_w + 2
    title_budget = max(8, budget - fixed)
    out: list[str] = []
    if prefix:
        out.append(prefix)
    header = f"Radient Cloud ({len(items)}):"
    out.append(header)
    if rows:
        col_head = f"  {'ID':<{id_w}}  {'STATUS':<{st_w}}  {'MODE':<{md_w}}  TITLE"
        out.append(col_head if len(col_head) <= budget else col_head[:budget])
    for cid, st, label, title in rows:
        tcell = (
            title
            if len(title) <= title_budget
            else title[: max(1, title_budget - 1)].rstrip() + "…"
        )
        line = f"  {cid:<{id_w}}  {st:<{st_w}}  {label:<{md_w}}  {tcell}".rstrip()
        out.append(line if len(line) <= budget else line[: budget - 1].rstrip() + "…")
    if not rows:
        out.append("  No Radient Cloud sessions yet. Start one with /new cloud [prompt].")
    out.append(
        "Use /resume cloud:<session_id> to open one, "
        "or /new cloud [cheap|fast] [prompt] to start one."
    )
    return "\n".join(out)


def is_cloud_session_row(row: Any) -> bool:
    """True for a canonical cloud row (`cloud:<id>` id, `kind="cloud"` or `locality="cloud"`)."""
    if row is None:
        return False
    d = row if isinstance(row, dict) else None
    rid = str((d.get("id") if d else getattr(row, "id", "")) or "")
    kind = str((d.get("kind") if d else getattr(row, "kind", "")) or "")
    loc = str((d.get("locality") if d else getattr(row, "locality", "")) or "")
    return rid.startswith("cloud:") or kind == "cloud" or loc == "cloud"


CLOUD_MARK = "☁"

CLOUD_NETWORK_CHOICES: tuple[tuple[str, str], ...] = (
    ("new", "Start a Radient Cloud session"),
    ("cheap", "Start on Radient Cloud (Cheaper)"),
    ("fast", "Start on Radient Cloud (Faster)"),
    # RFC §7.2: the /network cloud submenu offers the model choice beside the
    # speed. A peer word of `cheap`/`fast`, not a nested slot: it completes to
    # `/network cloud model <id> [prompt]`, the id being any Radient Pass
    # /v1/models model (orthogonal to Cheaper/Faster, RFC §6.2).
    ("model", "Pick the Radient Pass model for the session"),
)


def cloud_picker_preview_strings(row: Any) -> dict[str, Any]:
    """Build cloud preview header/fact lines with NO raw hex session id and NO local store read."""
    title = str(getattr(row, "name", "") or "").strip() or _untitled_label()
    brand = str(getattr(row, "owner_device_name", "") or "").strip() or CLOUD_BRAND
    tier = ""
    status_word = "Running" if getattr(row, "live_state", "") == "running" else "Cloud session"
    try:
        from local_operator.server.utils.cloud_facade import cloud_listing_cache

        sid = str(getattr(row, "id", "") or "")
        bare = sid[len("cloud:") :] if sid.startswith("cloud:") else sid
        cached, _ = cloud_listing_cache().snapshot()
        for s in cached:
            if str(getattr(s, "session_id", "")) == bare:
                mode = str(getattr(s, "compute_mode", "") or "cheap")
                tier = tier_label(mode) if mode in CLOUD_TIER_LABELS else ""
                status_word = cloud_status_label(getattr(s, "status", ""))
                break
    except Exception:  # noqa: BLE001 — cached metadata is decoration only
        pass
    parts = [p for p in (brand, tier, status_word) if p]
    status_line = " · ".join(parts)
    return {
        "title": title,
        "status_line": status_line,
        "lines": [
            status_line,
            "Runs on Radient Cloud (your computer stays off)",
            "Press Enter to open and continue this conversation",
            "Change compute speed or add files once open",
        ],
    }


def cloud_toggle_pin_notice(ok: bool) -> str:
    return "Updated pin on Radient Cloud." if ok else "Could not update cloud pin."


def cloud_refusal_action_hint(exc: BaseException, *, operation: str | None = None) -> str:
    """Separate non-duplicating console URL hint for TUI action affordances.

    Kept OUT of `cloud_refusal_copy_text` so locked refusal sentences stay verbatim
    (no repeated `Add credits`), while TUI surfaces that show an action line can
    still present the billing link once (UX 402 console-link expectation).
    """
    code = getattr(exc, "code", None)
    status = getattr(exc, "status", None)
    mapping = cloud_refusal_mapping(
        code if isinstance(code, str) else None,
        status=status if isinstance(status, int) and not isinstance(status, bool) else None,
        operation=operation,
    )
    if (
        mapping.remedy_key == "remedy.add_credits"
        and mapping.refusal_key != "refusal.billing_inactive"
    ):
        return "https://console.radienthq.com"
    return ""


def cloud_network_rows_line(width: int) -> str:
    """One-line `/network cloud` summary fitted to `width` without mid-word cuts."""
    full = "  /network cloud: list or start Radient Cloud sessions"
    budget = max(10, int(width))
    if len(full) <= budget:
        return full
    short = "  /network cloud: Radient Cloud"
    if len(short) <= budget:
        return short
    tiny = "  /network cloud"
    return tiny if len(tiny) <= budget else truncate_words("cloud", budget)
