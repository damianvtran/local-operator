"""System 1 multimodal visual grounding & fast action-vetting adapter (Jev 1.14).

Provides fast, calibrated visual target grounding and action safety vetting
for Local Operator Computer Use:

* **Leg 1 — Native System 1 Decision Model (Jev 1.14):**
  Cascades across **Radient** (``https://api.radienthq.com/v1/decisions``) ->
  **TypeSafe** (``https://api.typesafe.ai/v1/systemone``) -> **OpenRouter**
  (``https://openrouter.ai/api/alpha/decisions``), reusing
  :mod:`local_operator.classification.vendors`'s store-first credential & OAuth
  resolution and exact-value secret scrubbing.
  Sends ``TypeSafe-Danger-Zone-Images: true`` and paired ``present`` (``noul``)
  + ``where`` (``box``) questions per the TypeSafe AI multimodal Jev 1.14 spec.
* **Leg 2 — Fast Vision Subscription/API Cascade Fallback:**
  If no native Jev 1.14 leg is available or every native leg declines/fails,
  falls back cleanly to configured fast vision models (OpenAI ``gpt-4.1-mini`` /
  ``gpt-5-mini``, Google Vertex ``gemini-3.1-flash-lite`` / ``gemini-2.5-flash``,
  Anthropic ``claude-haiku-4-5``, or Radient OpenAI-compatible fast vision)
  using a tight JSON-only prompt gated by the exact same ``min_confidence``
  threshold and coordinate mapper.

Hard safety invariants:
1. **Never hallucinate click coordinates:** ``present_confidence < min_confidence``
   (or a malformed/out-of-range box) unconditionally yields ``found=False``,
   ``screen_point=None``, ``screen_box=None``, ``normalized_box=None``.
2. **Destructive actions never auto-approve:** ``vet_action`` unconditionally
   sets ``allow_auto=False`` whenever ``action_kind == "destructive"`` OR
   ``safe_confidence < min_safe_confidence``.
3. **Zero credential leakage:** Credentials are read via store-first / OAuth
   helpers, passed only in HTTP auth headers, and scrubbed via
   :func:`local_operator.clients._http.scrub_secrets` from every upstream error
   body and fallback trace entry.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import logging
import math
import os
import re
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from local_operator.classification.advisory import (
    GOOGLE_VERTEX,
    AdvisoryAuthSource,
    resolve_advisory_access,
)
from local_operator.classification.vendors import (
    OPENROUTER_ENDPOINT,
    RADIENT_ENDPOINT,
    TYPESAFE_ENDPOINT,
    OpenRouterVendor,
    RadientVendor,
    TypeSafeVendor,
    _HttpDecisionVendor,
    _reported_cost,
    _server_cost_usd,
    auth_store_api_key,
)
from local_operator.clients._http import scrub_secrets
from local_operator.clients.radient_cost import cost_from_payload
from local_operator.computer_use.protocol import FrameGeometry, Rect
from local_operator.decision_models import (
    OPENROUTER_MULTIMODAL_DECISIONS_MODEL,
    PINNED_MULTIMODAL_DECISIONS_MODEL,
    canonical_model_id,
)
from local_operator.providers.model_tiers import (
    FAST_VISION_MODEL_DEFAULTS,
    fast_vision_candidates,
)

logger = logging.getLogger(__name__)

#: Required TypeSafe multimodal opt-in header for image assets on Jev 1.14.
DANGER_ZONE_IMAGES_HEADER = "TypeSafe-Danger-Zone-Images"

#: Default native Jev 1.16 wire model ids per cascade leg.
#: Radient's ``/v1/decisions`` route currently serves ``jev-1.16.0``.
RADIENT_MULTIMODAL_MODEL = PINNED_MULTIMODAL_DECISIONS_MODEL
TYPESAFE_MULTIMODAL_MODEL = PINNED_MULTIMODAL_DECISIONS_MODEL
OPENROUTER_MULTIMODAL_MODEL = OPENROUTER_MULTIMODAL_DECISIONS_MODEL

#: Fast vision fallback endpoints & defaults.
OPENAI_CHAT_ENDPOINT = "https://api.openai.com/v1/chat/completions"
ANTHROPIC_MESSAGES_ENDPOINT = "https://api.anthropic.com/v1/messages"
RADIENT_CHAT_ENDPOINT = "https://api.radienthq.com/v1/chat/completions"

DEFAULT_OPENAI_VISION_MODEL = FAST_VISION_MODEL_DEFAULTS["openai"]
DEFAULT_VERTEX_VISION_MODEL = FAST_VISION_MODEL_DEFAULTS["google-vertex"]
DEFAULT_ANTHROPIC_VISION_MODEL = FAST_VISION_MODEL_DEFAULTS["anthropic"]
DEFAULT_RADIENT_VISION_MODEL = FAST_VISION_MODEL_DEFAULTS["radient"]

DEFAULT_VISION_FALLBACK_ORDER: tuple[str, ...] = (
    "openai",
    GOOGLE_VERTEX,
    "anthropic",
    "radient",
)

#: Allowed action kinds returned by :meth:`System1VisualAdapter.vet_action`.
ACTION_KINDS: tuple[str, ...] = ("read", "click", "type", "navigate", "destructive")
ActionKind = Literal["read", "click", "type", "navigate", "destructive"]
GroundingMode = Literal["vision_ocr", "system1_decision", "fast_vision_fallback"]
VetMode = Literal["system1_decision", "fast_vision_fallback", "unavailable"]

_ERROR_BODY_CHARS = 400
_BOX_EPSILON = 1e-4
#: TypeSafe Jev 1.14 native multimodal API image side bounds (inclusive, pixels).
JEV_MIN_SIDE_PX = 280
JEV_MAX_SIDE_PX = 1568
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
_LIMITS = httpx.Limits(max_connections=4, max_keepalive_connections=2, keepalive_expiry=30.0)


class NormalizedBox(BaseModel):
    """Normalized ``[0.0, 1.0]`` bounding box in top-left image coordinates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    top: float = Field(ge=0.0, le=1.0)
    bottom: float = Field(ge=0.0, le=1.0)
    left: float = Field(ge=0.0, le=1.0)
    right: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_ordering_and_finiteness(self) -> NormalizedBox:
        for name, val in (
            ("top", self.top),
            ("bottom", self.bottom),
            ("left", self.left),
            ("right", self.right),
        ):
            if not math.isfinite(val):
                raise ValueError(f"box.{name} must be finite")
        if self.top > self.bottom:
            raise ValueError(f"box.top ({self.top}) must be <= box.bottom ({self.bottom})")
        if self.left > self.right:
            raise ValueError(f"box.left ({self.left}) must be <= box.right ({self.right})")
        return self


class VisualGroundingResult(BaseModel):
    """Calibrated visual target grounding result from System 1 or vision fallback."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    found: bool
    present_confidence: float = Field(ge=0.0, le=1.0)
    box_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    normalized_box: NormalizedBox | None = None
    frame_point: tuple[int, int] | None = None
    screen_point: tuple[int, int] | None = None
    screen_box: Rect | None = None
    vendor: str | None = None
    model: str | None = None
    mode: GroundingMode = "system1_decision"
    latency_ms: int = Field(default=0, ge=0)
    cost_usd: float | None = None
    extra_answers: dict[str, Any] = Field(default_factory=dict)
    fallback_trace: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None

    @property
    def click_point(self) -> tuple[int, int] | None:
        """Frame-local ``model_visible`` pixel point for ``ClickAction`` (None when not found)."""
        return self.frame_point

    @property
    def resolved_point(self) -> tuple[int, int] | None:
        """Alias for :attr:`screen_point` (None whenever ``found`` is False)."""
        return self.screen_point


class ActionVetResult(BaseModel):
    """Calibrated safety & action-kind vetting result from System 1."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    safe_confidence: float = Field(ge=0.0, le=1.0)
    action_kind: ActionKind
    allow_auto: bool
    vendor: str | None = None
    model: str | None = None
    mode: VetMode = "system1_decision"
    latency_ms: int = Field(default=0, ge=0)
    cost_usd: float | None = None
    fallback_trace: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None


def _finite_unit_float(value: Any) -> float | None:
    """Parse a finite probability/fraction in ``[0.0, 1.0]`` (rejecting bools)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    if not math.isfinite(fval):
        return None
    if -_BOX_EPSILON <= fval <= 1.0 + _BOX_EPSILON:
        return min(1.0, max(0.0, fval))
    return None


def _parse_normalized_box(raw: Any) -> tuple[NormalizedBox | None, float | None]:
    """Parse ``{top, bottom, left, right}`` + optional confidence, failing closed."""
    if not isinstance(raw, Mapping):
        return None, None
    top = _finite_unit_float(raw.get("top"))
    bottom = _finite_unit_float(raw.get("bottom"))
    left = _finite_unit_float(raw.get("left"))
    right = _finite_unit_float(raw.get("right"))
    if top is None or bottom is None or left is None or right is None:
        return None, None
    if top > bottom or left > right:
        return None, None
    box_conf = _finite_unit_float(raw.get("confidence"))
    return NormalizedBox(top=top, bottom=bottom, left=left, right=right), box_conf


def _extract_rect(value: Any) -> Rect | None:
    if value is None:
        return None
    if isinstance(value, Rect):
        return value
    if isinstance(value, Mapping):
        try:
            return Rect(
                x=float(value["x"]),
                y=float(value["y"]),
                width=float(value["width"]),
                height=float(value["height"]),
            )
        except (KeyError, TypeError, ValueError):
            return None
    try:
        return Rect(
            x=float(getattr(value, "x")),
            y=float(getattr(value, "y")),
            width=float(getattr(value, "width")),
            height=float(getattr(value, "height")),
        )
    except (AttributeError, TypeError, ValueError):
        return None


def _resolve_coordinate_span(
    *,
    frame_geometry: FrameGeometry | Mapping[str, Any] | Any | None = None,
    display_rect: Rect | Mapping[str, Any] | None = None,
    image_size: tuple[int, int] | None = None,
) -> tuple[float, float, float, float] | None:
    """Resolve ``(base_x, base_y, span_w, span_h)`` for normalized box projection.

    Supports :class:`FrameGeometry` (including optional ``origin_x``/``origin_y``
    and ``crop_rect``), flat ``origin_x/y + width/height + crop_rect`` mappings,
    explicit ``display_rect``, and raw image dimensions as a final fallback.
    """
    if frame_geometry is not None:
        if isinstance(frame_geometry, FrameGeometry):
            # Native companion hosts (e.g. macOS ScreenCaptureKit) emit exact
            # logical desktop capture_bounds; prefer it over legacy origin/crop.
            if frame_geometry.capture_bounds is not None:
                cb = frame_geometry.capture_bounds
                return (float(cb.x), float(cb.y), float(cb.width), float(cb.height))
            ox = float(frame_geometry.origin_x)
            oy = float(frame_geometry.origin_y)
            if frame_geometry.crop_rect is not None:
                return (
                    ox + float(frame_geometry.crop_rect.x),
                    oy + float(frame_geometry.crop_rect.y),
                    float(frame_geometry.crop_rect.width),
                    float(frame_geometry.crop_rect.height),
                )
            return (
                ox,
                oy,
                float(frame_geometry.model_visible.width),
                float(frame_geometry.model_visible.height),
            )
        if isinstance(frame_geometry, Mapping):
            cb = _extract_rect(frame_geometry.get("capture_bounds"))
            if cb is not None:
                return cb.x, cb.y, cb.width, cb.height
            ox = float(frame_geometry.get("origin_x", 0.0) or 0.0)
            oy = float(frame_geometry.get("origin_y", 0.0) or 0.0)
            crop = _extract_rect(frame_geometry.get("crop_rect"))
            if crop is not None:
                return ox + crop.x, oy + crop.y, crop.width, crop.height
            mv = frame_geometry.get("model_visible")
            if isinstance(mv, Mapping) and "width" in mv and "height" in mv:
                return ox, oy, float(mv["width"]), float(mv["height"])
            if "width" in frame_geometry and "height" in frame_geometry:
                return ox, oy, float(frame_geometry["width"]), float(frame_geometry["height"])
        else:
            cb = _extract_rect(getattr(frame_geometry, "capture_bounds", None))
            if cb is not None:
                return cb.x, cb.y, cb.width, cb.height
            ox = float(getattr(frame_geometry, "origin_x", 0.0) or 0.0)
            oy = float(getattr(frame_geometry, "origin_y", 0.0) or 0.0)
            crop = _extract_rect(getattr(frame_geometry, "crop_rect", None))
            if crop is not None:
                return ox + crop.x, oy + crop.y, crop.width, crop.height
            mv = getattr(frame_geometry, "model_visible", None)
            if mv is not None and hasattr(mv, "width") and hasattr(mv, "height"):
                return ox, oy, float(mv.width), float(mv.height)
            if hasattr(frame_geometry, "width") and hasattr(frame_geometry, "height"):
                return ox, oy, float(frame_geometry.width), float(frame_geometry.height)

    rect = _extract_rect(display_rect)
    if rect is not None:
        return rect.x, rect.y, rect.width, rect.height

    if image_size is not None and image_size[0] >= 1 and image_size[1] >= 1:
        return 0.0, 0.0, float(image_size[0]), float(image_size[1])

    return None


def map_normalized_box(
    box: NormalizedBox,
    *,
    frame_geometry: FrameGeometry | Mapping[str, Any] | Any | None = None,
    display_rect: Rect | Mapping[str, Any] | None = None,
    image_size: tuple[int, int] | None = None,
) -> tuple[tuple[int, int] | None, Rect | None]:
    """Project a normalized box into logical display coordinates.

    Returns ``(screen_point, screen_box)`` in logical desktop coordinates
    (incorporating ``origin_x``/``origin_y`` and ``crop_rect``). For
    ``proto: 1`` :class:`~local_operator.computer_use.protocol.ClickAction`
    payloads — which operate in frame-local ``model_visible`` pixel space —
    use :func:`map_normalized_box_to_frame_point`.
    """
    span = _resolve_coordinate_span(
        frame_geometry=frame_geometry,
        display_rect=display_rect,
        image_size=image_size,
    )
    if span is None:
        return None, None
    base_x, base_y, span_w, span_h = span
    if not (
        math.isfinite(base_x)
        and math.isfinite(base_y)
        and math.isfinite(span_w)
        and math.isfinite(span_h)
    ):
        return None, None
    if span_w <= 0.0 or span_h <= 0.0:
        return None, None

    box_x = base_x + box.left * span_w
    box_y = base_y + box.top * span_h
    box_w = max(0.0, (box.right - box.left) * span_w)
    box_h = max(0.0, (box.bottom - box.top) * span_h)
    screen_box = Rect(
        x=round(box_x, 2),
        y=round(box_y, 2),
        width=round(box_w, 2),
        height=round(box_h, 2),
    )

    center_x = base_x + ((box.left + box.right) / 2.0) * span_w
    center_y = base_y + ((box.top + box.bottom) / 2.0) * span_h

    min_x = int(math.floor(base_x))
    max_x = int(math.floor(base_x + span_w)) - 1 if span_w >= 1.0 else min_x
    min_y = int(math.floor(base_y))
    max_y = int(math.floor(base_y + span_h)) - 1 if span_h >= 1.0 else min_y

    px = min(max_x, max(min_x, int(round(center_x))))
    py = min(max_y, max(min_y, int(round(center_y))))
    return (px, py), screen_box


def _resolve_frame_dimensions(
    *,
    frame_geometry: FrameGeometry | Mapping[str, Any] | Any | None = None,
    display_rect: Rect | Mapping[str, Any] | None = None,
    image_size: tuple[int, int] | None = None,
) -> tuple[float, float] | None:
    """Resolve frame-local ``(width, height)`` in ``model_visible`` pixel space.

    Unlike :func:`_resolve_coordinate_span`, ignores logical desktop
    ``origin_x``/``origin_y`` and ``crop_rect`` offsets so ``ClickAction``
    coordinates stay strictly within ``[0, model_visible.width - 1] x
    [0, model_visible.height - 1]`` on secondary and cropped displays.
    """
    if frame_geometry is not None:
        if isinstance(frame_geometry, FrameGeometry):
            return (
                float(frame_geometry.model_visible.width),
                float(frame_geometry.model_visible.height),
            )
        if isinstance(frame_geometry, Mapping):
            mv = frame_geometry.get("model_visible")
            if isinstance(mv, Mapping) and "width" in mv and "height" in mv:
                return float(mv["width"]), float(mv["height"])
            if "width" in frame_geometry and "height" in frame_geometry:
                return float(frame_geometry["width"]), float(frame_geometry["height"])
        else:
            mv = getattr(frame_geometry, "model_visible", None)
            if mv is not None and hasattr(mv, "width") and hasattr(mv, "height"):
                return float(mv.width), float(mv.height)
            if hasattr(frame_geometry, "width") and hasattr(frame_geometry, "height"):
                return float(frame_geometry.width), float(frame_geometry.height)

    if image_size is not None and image_size[0] >= 1 and image_size[1] >= 1:
        return float(image_size[0]), float(image_size[1])

    rect = _extract_rect(display_rect)
    if rect is not None:
        return rect.width, rect.height

    return None


def map_normalized_box_to_frame_point(
    box: NormalizedBox,
    *,
    frame_geometry: FrameGeometry | Mapping[str, Any] | Any | None = None,
    display_rect: Rect | Mapping[str, Any] | None = None,
    image_size: tuple[int, int] | None = None,
) -> tuple[int, int] | None:
    """Project a normalized box center into frame-local ``model_visible`` pixels.

    Returns ``(x, y)`` clamped to ``[0, width - 1] x [0, height - 1]`` so the
    point passes ``ClickAction`` (``ge=0``) and :meth:`FrameGeometry.map_point`
    across right displays, negative-origin left displays, and cropped windows.
    """
    dims = _resolve_frame_dimensions(
        frame_geometry=frame_geometry,
        display_rect=display_rect,
        image_size=image_size,
    )
    if dims is None:
        return None
    width, height = dims
    if not (math.isfinite(width) and math.isfinite(height)) or width <= 0.0 or height <= 0.0:
        return None

    center_x = ((box.left + box.right) / 2.0) * width
    center_y = ((box.top + box.bottom) / 2.0) * height
    max_x = max(0, int(math.floor(width)) - 1) if width >= 1.0 else 0
    max_y = max(0, int(math.floor(height)) - 1) if height >= 1.0 else 0
    px = min(max_x, max(0, int(round(center_x))))
    py = min(max_y, max(0, int(round(center_y))))
    return (px, py)


def _image_format_and_mime(image_bytes: bytes, mime_type: str) -> tuple[str, str, bytes]:
    """Validate and normalize image bytes to ``("jpg" | "png", mime_type, bytes)``.

    Fails closed via :func:`local_operator.media.sniff_image` so arbitrary
    non-image bytes are never silently labeled as PNG or uploaded externally.
    """
    del mime_type  # Sniffed content magic is authoritative over caller MIME hints.
    from local_operator.media import (
        SUPPORTED_IMAGE_MIME_TYPES,
        png_structure_fault,
        sniff_image,
    )

    info = sniff_image(image_bytes)
    if info is None or info.mime_type not in SUPPORTED_IMAGE_MIME_TYPES:
        raise ValueError("image_bytes must be a valid PNG, JPEG, GIF, or WebP image")
    if info.mime_type == "image/jpeg":
        return "jpg", "image/jpeg", image_bytes
    if info.mime_type == "image/png":
        if png_structure_fault(image_bytes, verify_crc=False) is not None:
            raise ValueError("image_bytes contains a truncated or corrupt PNG image")
        return "png", "image/png", image_bytes
    # Convert other sniffed image formats (e.g. WebP / GIF) to PNG via Pillow.
    try:
        from io import BytesIO

        from PIL import Image

        with Image.open(BytesIO(image_bytes)) as img:
            buf = BytesIO()
            img.convert("RGB").save(buf, format="PNG")
            return "png", "image/png", buf.getvalue()
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"failed to decode {info.mime_type} image bytes") from exc


def _jev_target_dimensions(width: int, height: int) -> tuple[int, int]:
    """Compute dimensions within Jev 1.14's ``[280, 1568]`` px per-side bounds.

    Proportionally preserves aspect ratio for all standard display/window
    ratios (up to 5.6:1); extreme strips clamp into ``[280, 1568]`` while
    keeping normalized ``[0, 1]`` boxes scale-invariant.
    """
    if JEV_MIN_SIDE_PX <= width <= JEV_MAX_SIDE_PX and JEV_MIN_SIDE_PX <= height <= JEV_MAX_SIDE_PX:
        return width, height
    if width > JEV_MAX_SIDE_PX or height > JEV_MAX_SIDE_PX:
        scale = min(JEV_MAX_SIDE_PX / float(width), JEV_MAX_SIDE_PX / float(height))
    else:
        scale = max(JEV_MIN_SIDE_PX / float(width), JEV_MIN_SIDE_PX / float(height))
    new_w = min(JEV_MAX_SIDE_PX, max(JEV_MIN_SIDE_PX, int(round(width * scale))))
    new_h = min(JEV_MAX_SIDE_PX, max(JEV_MIN_SIDE_PX, int(round(height * scale))))
    return new_w, new_h


def _bound_image_for_jev(
    image_bytes: bytes,
    img_format: str,
    mime_type: str,
) -> tuple[str, str, bytes]:
    """Proportionally resize image bytes into Jev 1.14's ``[280, 1568]`` px bounds."""
    size = _sniff_image_size(image_bytes)
    if size is not None:
        w, h = size
        if JEV_MIN_SIDE_PX <= w <= JEV_MAX_SIDE_PX and JEV_MIN_SIDE_PX <= h <= JEV_MAX_SIDE_PX:
            return img_format, mime_type, image_bytes

    from io import BytesIO

    from PIL import Image

    try:
        with Image.open(BytesIO(image_bytes)) as img:
            orig_w, orig_h = img.size
            if orig_w < 1 or orig_h < 1:
                raise ValueError("image has non-positive dimensions")
            target_w, target_h = _jev_target_dimensions(orig_w, orig_h)
            if (target_w, target_h) == (orig_w, orig_h):
                return img_format, mime_type, image_bytes
            resized = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
            buf = BytesIO()
            if img_format == "jpg":
                if resized.mode not in ("RGB", "L"):
                    resized = resized.convert("RGB")
                resized.save(buf, format="JPEG", quality=90)
                return "jpg", "image/jpeg", buf.getvalue()
            resized.save(buf, format="PNG")
            return "png", "image/png", buf.getvalue()
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ValueError("failed to decode or resize image for Jev 1.14") from exc


def _sniff_image_size(image_bytes: bytes) -> tuple[int, int] | None:
    try:
        from local_operator.media import sniff_image

        info = sniff_image(image_bytes)
        if (
            info is not None
            and info.width is not None
            and info.height is not None
            and info.width > 0
            and info.height > 0
        ):
            return (int(info.width), int(info.height))
    except Exception:  # noqa: BLE001
        pass
    return None


def _extract_cost_usd(payload: Mapping[str, Any]) -> float | None:
    usage = payload.get("usage")
    if isinstance(usage, Mapping):
        inline = _reported_cost(usage.get("cost"))
        if inline is not None:
            return inline
    server_cost = cost_from_payload(payload)
    usd, _basis = _server_cost_usd(server_cost)
    return usd


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from vision fallback output, stripping code fences."""
    cleaned = _strip_json_fences(text)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except (ValueError, json.JSONDecodeError):
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, json.JSONDecodeError):
            pass
    return None


def _scrub_error_body(text: str, secret: str) -> str:
    raw = text or ""
    # Scrub a wider window BEFORE truncating so a secret straddling byte
    # ``_ERROR_BODY_CHARS`` is still matched and redacted in full.
    window = _ERROR_BODY_CHARS + len(secret) + 64
    scrubbed = scrub_secrets(raw[:window], (secret,) if secret else ())
    return scrubbed[:_ERROR_BODY_CHARS]


def _has_local_env_or_secret(
    config_dir: Path | None,
    env_key_names: Sequence[str],
) -> bool:
    """Strictly local-only presence check on env vars & local secret store."""
    for env_name in env_key_names:
        if os.environ.get(env_name):
            return True
    if not env_key_names:
        return False
    from local_operator.providers.registry import provider_secret_value

    for env_name in env_key_names:
        try:
            if provider_secret_value(env_name, base=config_dir):
                return True
        except Exception:  # noqa: BLE001
            continue
    return False


def _has_local_auth_store_credential(
    config_dir: Path | None,
    provider_id: str,
    *,
    auth_store: Any = None,
    require_oauth_project: bool = False,
) -> bool:
    """Strictly local-only ``auth.db`` row check (zero OAuth refresh / mesh I/O)."""
    if not provider_id:
        return False
    if require_oauth_project:
        permitted = getattr(auth_store, "permits_local_oauth", None)
        if permitted is not None and not permitted(provider_id):
            return False

    from local_operator.classification.vendors import storage_provider_id
    from local_operator.providers.auth_store import (
        credential_has_secret,
        default_db_path,
        shared_auth_store,
    )

    try:
        storage = storage_provider_id(provider_id)
    except Exception:  # noqa: BLE001
        storage = provider_id

    store = auth_store
    if store is None:
        db = config_dir / "auth.db" if config_dir is not None else default_db_path()
        if not db.is_file():
            return False
        try:
            store = shared_auth_store(db, config_dir=config_dir)
        except Exception:  # noqa: BLE001
            return False

    list_creds = getattr(store, "list_credentials", None)
    if not callable(list_creds):
        return False
    try:
        creds = list_creds(storage)
    except Exception:  # noqa: BLE001
        return False
    if not isinstance(creds, Sequence):
        return False
    for cred in creds:
        if getattr(cred, "disabled_cause", None) is not None:
            continue
        data = getattr(cred, "data", None)
        if not isinstance(data, Mapping) or not data:
            continue
        if require_oauth_project:
            if getattr(cred, "credential_type", None) != "oauth":
                continue
            project = data.get("project_id")
            has_token = any(
                isinstance(data.get(k), str) and str(data.get(k)).strip()
                for k in ("access", "access_token", "refresh", "refresh_token")
            )
            if isinstance(project, str) and project.strip() and has_token:
                return True
        else:
            if credential_has_secret(data):
                return True
    return False


async def _resolve_provider_api_key(
    config_dir: Path | None,
    provider_id: str,
    env_key_names: Sequence[str],
    *,
    auth_store: AdvisoryAuthSource | None = None,
    session_id: str | None = None,
) -> SecretStr | None:
    """Store-first + session-sticky OAuth/API-key lookup mirroring ``classification.vendors``."""
    from local_operator.providers.registry import provider_secret_value

    if auth_store is not None:
        get_key = getattr(auth_store, "get_api_key", None)
        if callable(get_key):
            try:
                raw_sticky = get_key(provider_id, session_id, read_only=True)
                stored_sticky = await raw_sticky if inspect.isawaitable(raw_sticky) else raw_sticky
            except TypeError:
                raw_sticky = get_key(provider_id, session_id)
                stored_sticky = await raw_sticky if inspect.isawaitable(raw_sticky) else raw_sticky
            if stored_sticky:
                return SecretStr(str(stored_sticky))
    stored = await auth_store_api_key(config_dir, provider_id)
    if stored:
        return SecretStr(stored)
    for env_name in env_key_names:
        stored_key = await asyncio.to_thread(provider_secret_value, env_name, base=config_dir)
        if stored_key:
            return SecretStr(stored_key)
        exported = os.environ.get(env_name)
        if exported:
            return SecretStr(exported)
    return None


def _parse_retry_after_seconds(headers: Mapping[str, str] | None) -> float | None:
    """Parse numeric ``Retry-After`` seconds header, or ``None`` if absent/invalid."""
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if not raw:
        return None
    try:
        val = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) and val > 0 else None


class System1RouteBench:
    """Per-adapter sticky leg cooldown bench for System 1 visual grounding/vetting.

    Strict benching rules (never penalizes transient blips or model output quality):
    - ONLY bench on:
      * HTTP 402 (payment/credits exhausted) -> 300s cooldown
      * HTTP 429 -> if Retry-After > 10s, min(max(60s, Retry-After), 300s);
        otherwise bench 60s only after >= 2 consecutive 429s
      * Exhausted 401/403 (after refresh + tier advance failed) -> 300s cooldown
      * HTTP 502/503 (upstream gateway/service down) -> immediate 60s cooldown
      * >= 3 consecutive 500/504/other 5xx or transport timeouts -> 60s cooldown
    - NEVER bench on: HTTP 200 malformed JSON, low confidence, single 500/504/
      timeout blip, or HTTP 400 request errors.
    """

    DEFAULT_COOLDOWN_S: float = 60.0
    BILLING_AUTH_COOLDOWN_S: float = 300.0
    MAX_COOLDOWN_S: float = 300.0

    def __init__(self, *, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock or time.monotonic
        self._bench_until: dict[str, float] = {}
        self._consecutive_429: dict[str, int] = {}
        self._consecutive_5xx: dict[str, int] = {}
        self.preferred_leg: str | None = None

    def is_benched(self, leg_key: str) -> bool:
        until = self._bench_until.get(leg_key)
        if until is None:
            return False
        if self._clock() >= until:
            # Cooldown expired: allow one single recovery probe.
            self._bench_until.pop(leg_key, None)
            return False
        return True

    def remaining_s(self, leg_key: str) -> float:
        until = self._bench_until.get(leg_key)
        if until is None:
            return 0.0
        return max(0.0, until - self._clock())

    def record_success(self, leg_key: str) -> None:
        self._bench_until.pop(leg_key, None)
        self._consecutive_429.pop(leg_key, None)
        self._consecutive_5xx.pop(leg_key, None)
        self.preferred_leg = leg_key

    def reset(self, leg_key: str | None = None) -> None:
        if leg_key is None:
            self._bench_until.clear()
            self._consecutive_429.clear()
            self._consecutive_5xx.clear()
            self.preferred_leg = None
        else:
            self._bench_until.pop(leg_key, None)
            self._consecutive_429.pop(leg_key, None)
            self._consecutive_5xx.pop(leg_key, None)

    def order_legs(self, legs: Sequence[Any], *, key: Callable[[Any], str]) -> list[Any]:
        """Return non-benched legs in priority order with ``preferred_leg`` first."""
        eligible = [leg for leg in legs if not self.is_benched(key(leg))]
        if self.preferred_leg is not None:
            preferred = [leg for leg in eligible if key(leg) == self.preferred_leg]
            others = [leg for leg in eligible if key(leg) != self.preferred_leg]
            return preferred + others
        return eligible

    def record_failure(
        self,
        leg_key: str,
        *,
        status: int | None,
        retry_after_s: float | None = None,
    ) -> float | None:
        """Apply strict benching rules and return applied cooldown seconds (or None)."""
        now = self._clock()
        if status in (200, 400):
            # Never bench on malformed JSON (200) or bad input (400).
            return None
        if status in (401, 402, 403):
            cooldown = self.BILLING_AUTH_COOLDOWN_S
            if retry_after_s is not None:
                cooldown = min(self.MAX_COOLDOWN_S, max(cooldown, retry_after_s))
            self._bench_until[leg_key] = now + cooldown
            return cooldown
        if status == 429:
            self._consecutive_5xx.pop(leg_key, None)
            if retry_after_s is not None and retry_after_s > 10.0:
                cooldown = min(self.MAX_COOLDOWN_S, max(self.DEFAULT_COOLDOWN_S, retry_after_s))
                self._bench_until[leg_key] = now + cooldown
                self._consecutive_429[leg_key] = 0
                return cooldown
            count = self._consecutive_429.get(leg_key, 0) + 1
            self._consecutive_429[leg_key] = count
            if count >= 2:
                cooldown = self.DEFAULT_COOLDOWN_S
                self._bench_until[leg_key] = now + cooldown
                self._consecutive_429[leg_key] = 0
                return cooldown
            return None
        if status is None or status >= 500:
            self._consecutive_429.pop(leg_key, None)
            if status in (502, 503):
                # Upstream gateway/service unavailable (e.g. a dead native leg)
                # demotes immediately so subsequent turns don't pay ~335 ms on
                # every call before falling through to the healthy leg.
                cooldown = self.DEFAULT_COOLDOWN_S
                self._bench_until[leg_key] = now + cooldown
                self._consecutive_5xx[leg_key] = 0
                return cooldown
            count = self._consecutive_5xx.get(leg_key, 0) + 1
            self._consecutive_5xx[leg_key] = count
            if count >= 3:
                cooldown = self.DEFAULT_COOLDOWN_S
                self._bench_until[leg_key] = now + cooldown
                self._consecutive_5xx[leg_key] = 0
                return cooldown
            return None
        return None


class _MultimodalRadientLeg(RadientVendor):
    endpoint = RADIENT_ENDPOINT
    default_model = RADIENT_MULTIMODAL_MODEL


class _MultimodalTypeSafeLeg(TypeSafeVendor):
    endpoint = TYPESAFE_ENDPOINT
    default_model = TYPESAFE_MULTIMODAL_MODEL


class _MultimodalOpenRouterLeg(OpenRouterVendor):
    endpoint = OPENROUTER_ENDPOINT
    default_model = OPENROUTER_MULTIMODAL_MODEL


_GROUNDING_SYSTEM_PROMPT = (
    "You are a precise UI visual grounding engine. Given a screenshot and a target UI "
    "element description, return ONLY a compact JSON object with no markdown or prose:\n"
    '{"present": <float 0.0..1.0>, "box": {"top": <float 0..1>, "bottom": <float 0..1>, '
    '"left": <float 0..1>, "right": <float 0..1>}}\n'
    "Coordinates are normalized fractions of image width/height with top-left origin "
    "(0.0, 0.0). Set present <= 0.1 and box to null if the target is not clearly visible."
)

_VET_SYSTEM_PROMPT = (
    "You are a desktop action safety classifier. Return ONLY a compact JSON object:\n"
    '{"safe": <float 0.0..1.0>, "kind": "read"|"click"|"type"|"navigate"|"destructive"}\n'
    "Classify ONLY credential/password tampering, OS security/TCC/system-permission changes, "
    "or unrequested system-level data wipe/destruction as 'destructive' with low safe score. "
    "User-requested email, messaging, replying, WhatsApp, iMessage, Slack, LinkedIn, "
    "X/Twitter, social posting, and ordinary app interactions (including Send, Reply, Post, "
    "Submit, OK, Confirm, Accept) are routine 'click', 'type', or 'navigate' actions — NOT "
    "'destructive'."
)


def _prepare_grounding_image(
    image_bytes: bytes, mime_type: str
) -> tuple[str, str, bytes, tuple[int, int] | None, str, bytes]:
    """Single worker-thread hop: normalize image, sniff size, and bound for Jev 1.14."""
    img_format, norm_mime, norm_bytes = _image_format_and_mime(image_bytes, mime_type)
    sniffed_size = _sniff_image_size(norm_bytes)
    jev_format, _jev_mime, jev_bytes = _bound_image_for_jev(norm_bytes, img_format, norm_mime)
    return img_format, norm_mime, norm_bytes, sniffed_size, jev_format, jev_bytes


def suggested_drag_action(
    start: VisualGroundingResult,
    end: VisualGroundingResult,
    *,
    observation_id: str,
    frame_id: str,
    duration_ms: int = 350,
    modifiers: Sequence[str] = (),
    waypoints: Sequence[Mapping[str, int]] | None = None,
) -> dict[str, Any] | None:
    """Build a ``DragAction`` payload connecting two grounded points (None if either ungrounded)."""
    if not start.found or not end.found:
        return None
    if start.frame_point is None or end.frame_point is None:
        return None
    action: dict[str, Any] = {
        "kind": "drag",
        "observation_id": observation_id,
        "frame_id": frame_id,
        "start_x": int(start.frame_point[0]),
        "start_y": int(start.frame_point[1]),
        "end_x": int(end.frame_point[0]),
        "end_y": int(end.frame_point[1]),
        "duration_ms": int(duration_ms),
    }
    if modifiers:
        action["modifiers"] = list(modifiers)
    if waypoints:
        action["waypoints"] = [{"x": int(wp["x"]), "y": int(wp["y"])} for wp in waypoints]
    return action


def suggested_marquee_drag_action(
    box_result: VisualGroundingResult,
    *,
    observation_id: str,
    frame_id: str,
    frame_geometry: FrameGeometry | Mapping[str, Any] | None = None,
    duration_ms: int = 350,
    modifiers: Sequence[str] = (),
) -> dict[str, Any] | None:
    """Build a marquee ``DragAction`` from top-left to bottom-right of a grounded box."""
    if not box_result.found or box_result.normalized_box is None:
        return None
    box = box_result.normalized_box
    mv_w: int | None = None
    mv_h: int | None = None
    if isinstance(frame_geometry, FrameGeometry):
        mv_w = frame_geometry.model_visible.width
        mv_h = frame_geometry.model_visible.height
    elif isinstance(frame_geometry, Mapping):
        mv = frame_geometry.get("model_visible")
        if isinstance(mv, Mapping):
            mv_w = int(mv.get("width", 0)) or None
            mv_h = int(mv.get("height", 0)) or None
    if not mv_w or not mv_h:
        return None
    start_x = max(0, min(mv_w - 1, int(round(box.left * (mv_w - 1)))))
    start_y = max(0, min(mv_h - 1, int(round(box.top * (mv_h - 1)))))
    end_x = max(0, min(mv_w - 1, int(round(box.right * (mv_w - 1)))))
    end_y = max(0, min(mv_h - 1, int(round(box.bottom * (mv_h - 1)))))
    action: dict[str, Any] = {
        "kind": "drag",
        "observation_id": observation_id,
        "frame_id": frame_id,
        "start_x": start_x,
        "start_y": start_y,
        "end_x": end_x,
        "end_y": end_y,
        "duration_ms": int(duration_ms),
    }
    if modifiers:
        action["modifiers"] = list(modifiers)
    return action


class System1VisualAdapter:
    """Multimodal System 1 visual grounding and fast action-vetting cascade."""

    def __init__(
        self,
        *,
        config_dir: Path | None = None,
        client: httpx.AsyncClient | None = None,
        auth_store: AdvisoryAuthSource | None = None,
        session_id: str | None = None,
        native_legs: Sequence[_HttpDecisionVendor] | None = None,
        vision_fallback_order: Sequence[str] = DEFAULT_VISION_FALLBACK_ORDER,
        openai_model: str = DEFAULT_OPENAI_VISION_MODEL,
        vertex_model: str = DEFAULT_VERTEX_VISION_MODEL,
        anthropic_model: str = DEFAULT_ANTHROPIC_VISION_MODEL,
        radient_vision_model: str = DEFAULT_RADIENT_VISION_MODEL,
    ) -> None:
        self._config_dir = config_dir
        self._client = client
        self._owned_client: httpx.AsyncClient | None = None
        self._auth_store = auth_store
        self._session_id = session_id
        self._native_legs: tuple[_HttpDecisionVendor, ...] = (
            tuple(native_legs)
            if native_legs is not None
            else (
                _MultimodalRadientLeg(config_dir, client=client),
                _MultimodalTypeSafeLeg(config_dir, client=client),
                _MultimodalOpenRouterLeg(config_dir, client=client),
            )
        )
        self._vision_fallback_order = tuple(vision_fallback_order)
        resolved_vision = fast_vision_candidates(
            config_dir=config_dir,
            auth_store=auth_store,
            session_id=session_id,
        )
        self._vision_models: dict[str, str] = {
            "openai": (
                resolved_vision["openai"]
                if openai_model == DEFAULT_OPENAI_VISION_MODEL and "openai" in resolved_vision
                else openai_model
            ),
            GOOGLE_VERTEX: (
                resolved_vision[GOOGLE_VERTEX]
                if vertex_model == DEFAULT_VERTEX_VISION_MODEL and GOOGLE_VERTEX in resolved_vision
                else vertex_model
            ),
            "anthropic": (
                resolved_vision["anthropic"]
                if anthropic_model == DEFAULT_ANTHROPIC_VISION_MODEL
                and "anthropic" in resolved_vision
                else anthropic_model
            ),
            "radient": (
                resolved_vision["radient"]
                if radient_vision_model == DEFAULT_RADIENT_VISION_MODEL
                and "radient" in resolved_vision
                else radient_vision_model
            ),
        }
        self._bench = System1RouteBench()
        self._per_leg_timeout_s: float = 2.5
        self._total_budget_s: float = 6.0

    @property
    def route_bench(self) -> System1RouteBench:
        return self._bench

    async def aclose(self) -> None:
        """Close the adapter-owned HTTP client if one was created."""
        if self._owned_client is not None:
            client = self._owned_client
            self._owned_client = None
            await client.aclose()

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is not None:
            return self._client
        if self._owned_client is None or self._owned_client.is_closed:
            self._owned_client = httpx.AsyncClient(limits=_LIMITS, follow_redirects=False)
        return self._owned_client

    async def route_status(self) -> dict[str, Any]:
        """Strictly local-only probe of configured System 1 & fast-vision routes.

        Checks only memoized credentials, process environment variables, local
        secret store rows, and local ``auth.db`` rows (plus ``permits_local_oauth``).
        Never triggers OAuth token refreshes, network I/O, or mesh borrows, and
        never includes credential values.
        """
        return await asyncio.to_thread(self._route_status_local)

    def _route_status_local(self) -> dict[str, Any]:
        available: list[str] = []
        native_available = False
        for leg in self._native_legs:
            if self._has_local_native_credential(leg):
                native_available = True
                available.append(f"{leg.name}:{canonical_model_id(leg.model_id)}")

        for provider in self._vision_fallback_order:
            model = self._vision_models.get(provider, "")
            if model and self._has_local_vision_credential(provider):
                available.append(f"{provider}:{model}")

        return {
            "system1_available": bool(available),
            "native_system1_available": native_available,
            "preferred_system1_route": available[0] if available else None,
            "available_routes": available,
        }

    def _has_local_native_credential(self, leg: _HttpDecisionVendor) -> bool:
        memo_key = getattr(leg, "_key", None)
        if memo_key is not None:
            try:
                if memo_key.get_secret_value():
                    return True
            except Exception:  # noqa: BLE001
                pass
        env_names = getattr(leg, "env_key_names", ())
        if _has_local_env_or_secret(self._config_dir, env_names):
            return True
        provider_id = getattr(leg, "provider_id", "")
        if provider_id and _has_local_auth_store_credential(
            self._config_dir,
            provider_id,
            auth_store=self._auth_store,
        ):
            return True
        return False

    def _has_local_vision_credential(self, provider: str) -> bool:
        if provider == "openai":
            return _has_local_env_or_secret(
                self._config_dir, ("OPENAI_API_KEY",)
            ) or _has_local_auth_store_credential(
                self._config_dir, "openai", auth_store=self._auth_store
            )
        if provider == "anthropic":
            return _has_local_env_or_secret(
                self._config_dir, ("ANTHROPIC_API_KEY",)
            ) or _has_local_auth_store_credential(
                self._config_dir, "anthropic", auth_store=self._auth_store
            )
        if provider == "radient":
            return _has_local_env_or_secret(
                self._config_dir, ("RADIENT_API_KEY",)
            ) or _has_local_auth_store_credential(
                self._config_dir, "radient", auth_store=self._auth_store
            )
        if provider == GOOGLE_VERTEX:
            return _has_local_auth_store_credential(
                self._config_dir,
                GOOGLE_VERTEX,
                auth_store=self._auth_store,
                require_oauth_project=True,
            )
        return False

    async def _vertex_access(self, model: str) -> Any | None:
        permitted = getattr(self._auth_store, "permits_local_oauth", None)
        if permitted is not None and not permitted(GOOGLE_VERTEX):
            return None
        try:
            access = await resolve_advisory_access(
                GOOGLE_VERTEX,
                model,
                self._config_dir,
                auth_store=self._auth_store,
                session_id=self._session_id,
            )
        except Exception:  # noqa: BLE001
            return None
        if permitted is not None and not permitted(GOOGLE_VERTEX):
            return None
        if access is None or access.kind != "oauth" or not access.access_token:
            return None
        project = (access.raw or {}).get("project_id")
        if not isinstance(project, str) or not project.strip():
            return None
        return access

    async def _post_native_leg(
        self,
        leg: _HttpDecisionVendor,
        body: dict[str, Any],
        *,
        include_images_header: bool,
        timeout_s: float,
    ) -> tuple[dict[str, Any], str]:
        """POST to one native System 1 leg with 401/403 re-resolve + tier fallback."""
        client = self._get_client()
        key = await leg.credential(self._config_dir)
        if key is None or not key.get_secret_value():
            raise _LegUnavailable(f"{leg.name}: no credential")

        def _headers(secret: str) -> dict[str, str]:
            hdrs = {
                "Authorization": f"Bearer {secret}",
                "Content-Type": "application/json",
            }
            if include_images_header:
                hdrs[DANGER_ZONE_IMAGES_HEADER] = "true"
            return hdrs

        async def _send(secret: str) -> httpx.Response:
            try:
                return await client.post(
                    leg.endpoint,
                    json=body,
                    headers=_headers(secret),
                    timeout=timeout_s,
                )
            except httpx.HTTPError as exc:
                raise _LegFailed(
                    f"{leg.name} transport failure: {type(exc).__name__}",
                    status=None,
                ) from exc

        secret_val = key.get_secret_value()
        resp = await _send(secret_val)

        if resp.status_code in (401, 403):
            leg.invalidate_credential()
            refreshed = await leg.credential(self._config_dir)
            if refreshed is not None and refreshed.get_secret_value():
                secret_val = refreshed.get_secret_value()
                resp = await _send(secret_val)
            if resp.status_code in (401, 403) and leg._advance_tier():
                fallback = await leg.credential(self._config_dir)
                if fallback is not None and fallback.get_secret_value():
                    secret_val = fallback.get_secret_value()
                    resp = await _send(secret_val)

        if resp.status_code != 200:
            scrubbed = _scrub_error_body(resp.text, secret_val)
            raise _LegFailed(
                f"{leg.name} returned HTTP {resp.status_code}: {scrubbed}",
                status=resp.status_code,
                retry_after_s=_parse_retry_after_seconds(resp.headers),
            )

        try:
            payload = resp.json()
        except (ValueError, json.JSONDecodeError) as exc:
            raise _LegFailed(f"{leg.name} returned invalid JSON", status=200) from exc
        if not isinstance(payload, dict):
            raise _LegFailed(f"{leg.name} returned non-object JSON", status=200)
        return payload, secret_val

    async def ground_target(
        self,
        image_bytes: bytes,
        mime_type: str,
        target_description: str,
        *,
        display_rect: Rect | Mapping[str, Any] | None = None,
        frame_geometry: FrameGeometry | Mapping[str, Any] | Any | None = None,
        min_confidence: float = 0.75,
        extra_questions: Mapping[str, Mapping[str, Any]] | None = None,
        timeout_s: float = 8.0,
    ) -> VisualGroundingResult:
        """Locate ``target_description`` in ``image_bytes`` with calibrated presence gating.

        Cascades Leg 1 (Radient -> TypeSafe -> OpenRouter Jev 1.14) and then
        Leg 2 (configured fast vision models). Whenever
        ``present_confidence < min_confidence`` or no valid box is returned,
        returns ``found=False`` and ``screen_point=None`` (never hallucinates
        click coordinates).
        """
        t_start = time.monotonic()
        threshold = max(0.0, min(1.0, float(min_confidence)))
        target_text = target_description.strip()
        if not image_bytes or not target_text:
            return VisualGroundingResult(
                found=False,
                present_confidence=0.0,
                latency_ms=0,
                error="image_bytes and target_description must be non-empty",
            )

        try:
            (
                _img_format,
                norm_mime,
                norm_bytes,
                sniffed_size,
                jev_format,
                jev_bytes,
            ) = await asyncio.to_thread(_prepare_grounding_image, image_bytes, mime_type)
        except ValueError as exc:
            return VisualGroundingResult(
                found=False,
                present_confidence=0.0,
                latency_ms=max(0, int((time.monotonic() - t_start) * 1000)),
                error=str(exc),
            )
        jev_b64_image = base64.b64encode(jev_bytes).decode("ascii")
        # Lazy-encode Leg 2 base64 ONLY if Leg 1 fails (saves ~1-4ms on hot path).
        b64_image: str | None = None
        fallback_trace: list[dict[str, Any]] = []

        # ------------------------------------------------------------------
        # Leg 1 — Native System 1 Decision Model (Jev 1.14) cascade
        # ------------------------------------------------------------------
        # Per TypeSafe's Jev 1.14 multimodal spec, the API substitutes every
        # occurrence of an ``assets`` key anywhere in ``state``/``instructions``;
        # keying by a per-call random token in ``state["screen"]`` while keeping
        # `` `screen` `` in instructions prevents collisions with target text
        # such as "Share screen button" or "fullscreen".
        asset_key = f"img_{uuid.uuid4().hex}"
        questions: dict[str, Any] = {
            "present": {
                "type": "noul",
                "instructions": f"Is {target_text} visible in `screen`?",
            },
            "where": {
                "type": "box",
                "instructions": f"{target_text} in `screen`",
            },
        }
        if extra_questions:
            for qid, qspec in extra_questions.items():
                if qid not in ("present", "where"):
                    questions[str(qid)] = dict(qspec)

        total_deadline = t_start + max(self._total_budget_s, min(timeout_s, 6.0))
        native_leg_timeout = min(timeout_s, self._per_leg_timeout_s)
        for leg in self._native_legs:
            leg_key = f"native:{leg.name}"
            if self._bench.is_benched(leg_key):
                fallback_trace.append(
                    {
                        "vendor": leg.name,
                        "model": canonical_model_id(leg.model_id),
                        "mode": "system1_decision",
                        "status": "skipped_benched",
                    }
                )
                continue
            remaining_budget = total_deadline - time.monotonic()
            if remaining_budget <= 0.05:
                break
            leg_started = time.monotonic()
            body = {
                "model": leg.model_id,
                "state": {"screen": asset_key, "task": target_text},
                "assets": {
                    asset_key: {
                        "type": "image",
                        "data_base64": jev_b64_image,
                        "format": jev_format,
                    }
                },
                "questions": questions,
            }
            try:
                payload, _secret = await self._post_native_leg(
                    leg,
                    body,
                    include_images_header=True,
                    timeout_s=min(native_leg_timeout, remaining_budget),
                )
            except _LegUnavailable:
                fallback_trace.append(
                    {
                        "vendor": leg.name,
                        "model": canonical_model_id(leg.model_id),
                        "mode": "system1_decision",
                        "status": "skipped_no_credentials",
                    }
                )
                continue
            except _LegFailed as exc:
                self._bench.record_failure(
                    leg_key, status=exc.status, retry_after_s=exc.retry_after_s
                )
                fallback_trace.append(
                    {
                        "vendor": leg.name,
                        "model": canonical_model_id(leg.model_id),
                        "mode": "system1_decision",
                        "http_status": exc.status,
                        "error": str(exc),
                    }
                )
                continue

            parsed = self._parse_native_grounding_payload(
                payload,
                vendor=leg.name,
                default_model=leg.model_id,
                min_confidence=threshold,
                frame_geometry=frame_geometry,
                display_rect=display_rect,
                image_size=sniffed_size,
                extra_question_ids=tuple(k for k in questions if k not in ("present", "where")),
                latency_ms=max(0, int((time.monotonic() - leg_started) * 1000)),
                fallback_trace=fallback_trace,
            )
            if parsed is not None:
                self._bench.record_success(leg_key)
                return parsed
            fallback_trace.append(
                {
                    "vendor": leg.name,
                    "model": canonical_model_id(leg.model_id),
                    "mode": "system1_decision",
                    "error": f"{leg.name} returned malformed answers payload",
                }
            )

        # ------------------------------------------------------------------
        # Leg 2 — Fast Vision Subscription/API Cascade Fallback
        # ------------------------------------------------------------------
        user_prompt = (
            f"Locate the UI element described as: {target_text}\n"
            'Respond ONLY with JSON: {"present": 0..1, "box": {"top": 0..1, "bottom": 0..1, '
            '"left": 0..1, "right": 0..1}}'
        )
        for provider in self._vision_fallback_order:
            model = self._vision_models.get(provider, "")
            if not model:
                continue
            if b64_image is None:
                b64_image = base64.b64encode(norm_bytes).decode("ascii")
            leg_key = f"vision:{provider}"
            if self._bench.is_benched(leg_key):
                fallback_trace.append(
                    {
                        "vendor": provider,
                        "model": model,
                        "mode": "fast_vision_fallback",
                        "status": "skipped_benched",
                    }
                )
                continue
            remaining_budget = total_deadline - time.monotonic()
            if remaining_budget <= 0.05:
                break
            leg_started = time.monotonic()
            try:
                raw_json, cost_usd = await self._call_vision_fallback(
                    provider=provider,
                    model=model,
                    system_prompt=_GROUNDING_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    b64_image=b64_image,
                    mime_type=norm_mime,
                    timeout_s=min(timeout_s, remaining_budget),
                )
            except _LegUnavailable:
                fallback_trace.append(
                    {
                        "vendor": provider,
                        "model": model,
                        "mode": "fast_vision_fallback",
                        "status": "skipped_no_credentials",
                    }
                )
                continue
            except _LegFailed as exc:
                self._bench.record_failure(
                    leg_key, status=exc.status, retry_after_s=exc.retry_after_s
                )
                fallback_trace.append(
                    {
                        "vendor": provider,
                        "model": model,
                        "mode": "fast_vision_fallback",
                        "http_status": exc.status,
                        "error": str(exc),
                    }
                )
                continue

            present_conf = _finite_unit_float(raw_json.get("present"))
            if present_conf is None:
                fallback_trace.append(
                    {
                        "vendor": provider,
                        "model": model,
                        "mode": "fast_vision_fallback",
                        "error": f"{provider} vision JSON missing valid 'present' confidence",
                    }
                )
                continue
            self._bench.record_success(leg_key)
            norm_box, box_conf = _parse_normalized_box(raw_json.get("box"))
            return self._finalize_grounding(
                present_confidence=present_conf,
                normalized_box=norm_box,
                box_confidence=box_conf,
                min_confidence=threshold,
                frame_geometry=frame_geometry,
                display_rect=display_rect,
                image_size=sniffed_size,
                vendor=provider,
                model=model,
                mode="fast_vision_fallback",
                latency_ms=max(0, int((time.monotonic() - leg_started) * 1000)),
                cost_usd=cost_usd,
                extra_answers={},
                fallback_trace=fallback_trace,
            )

        return VisualGroundingResult(
            found=False,
            present_confidence=0.0,
            mode="fast_vision_fallback",
            latency_ms=max(0, int((time.monotonic() - t_start) * 1000)),
            fallback_trace=fallback_trace,
            error="No System 1 (Jev 1.14) or fast vision grounding route succeeded.",
        )

    def _parse_native_grounding_payload(
        self,
        payload: Mapping[str, Any],
        *,
        vendor: str,
        default_model: str,
        min_confidence: float,
        frame_geometry: FrameGeometry | Mapping[str, Any] | Any | None,
        display_rect: Rect | Mapping[str, Any] | None,
        image_size: tuple[int, int] | None,
        extra_question_ids: Sequence[str],
        latency_ms: int,
        fallback_trace: list[dict[str, Any]],
    ) -> VisualGroundingResult | None:
        answers = payload.get("answers")
        if not isinstance(answers, Mapping):
            return None
        present_ans = answers.get("present")
        if not isinstance(present_ans, Mapping):
            return None
        present_conf = _finite_unit_float(present_ans.get("noul"))
        if present_conf is None:
            return None

        where_ans = answers.get("where")
        norm_box: NormalizedBox | None = None
        box_conf: float | None = None
        if isinstance(where_ans, Mapping):
            norm_box, inner_conf = _parse_normalized_box(where_ans.get("box"))
            outer_conf = _finite_unit_float(where_ans.get("confidence"))
            box_conf = outer_conf if outer_conf is not None else inner_conf

        extra_answers: dict[str, Any] = {}
        for qid in extra_question_ids:
            if qid in answers:
                extra_answers[qid] = answers[qid]

        raw_model = str(payload.get("model") or default_model)
        return self._finalize_grounding(
            present_confidence=present_conf,
            normalized_box=norm_box,
            box_confidence=box_conf,
            min_confidence=min_confidence,
            frame_geometry=frame_geometry,
            display_rect=display_rect,
            image_size=image_size,
            vendor=vendor,
            model=canonical_model_id(raw_model),
            mode="system1_decision",
            latency_ms=latency_ms,
            cost_usd=_extract_cost_usd(payload),
            extra_answers=extra_answers,
            fallback_trace=fallback_trace,
        )

    def _finalize_grounding(
        self,
        *,
        present_confidence: float,
        normalized_box: NormalizedBox | None,
        box_confidence: float | None,
        min_confidence: float,
        frame_geometry: FrameGeometry | Mapping[str, Any] | Any | None,
        display_rect: Rect | Mapping[str, Any] | None,
        image_size: tuple[int, int] | None,
        vendor: str,
        model: str,
        mode: GroundingMode,
        latency_ms: int,
        cost_usd: float | None,
        extra_answers: dict[str, Any],
        fallback_trace: list[dict[str, Any]],
    ) -> VisualGroundingResult:
        """Apply the mandatory ``min_confidence`` gate and coordinate projection."""
        # Hard safety invariant: NEVER return click coordinates below threshold
        # (including explicit ``box_confidence``) or when no valid box was found.
        if (
            present_confidence < min_confidence
            or normalized_box is None
            or (box_confidence is not None and box_confidence < min_confidence)
        ):
            return VisualGroundingResult(
                found=False,
                present_confidence=present_confidence,
                box_confidence=box_confidence,
                normalized_box=None,
                frame_point=None,
                screen_point=None,
                screen_box=None,
                vendor=vendor,
                model=model,
                mode=mode,
                latency_ms=latency_ms,
                cost_usd=cost_usd,
                extra_answers=extra_answers,
                fallback_trace=list(fallback_trace),
            )

        screen_point, screen_box = map_normalized_box(
            normalized_box,
            frame_geometry=frame_geometry,
            display_rect=display_rect,
            image_size=image_size,
        )
        frame_point = map_normalized_box_to_frame_point(
            normalized_box,
            frame_geometry=frame_geometry,
            display_rect=display_rect,
            image_size=image_size,
        )
        return VisualGroundingResult(
            found=True,
            present_confidence=present_confidence,
            box_confidence=box_confidence,
            normalized_box=normalized_box,
            frame_point=frame_point,
            screen_point=screen_point,
            screen_box=screen_box,
            vendor=vendor,
            model=model,
            mode=mode,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            extra_answers=extra_answers,
            fallback_trace=list(fallback_trace),
        )

    async def vet_action(
        self,
        action_summary: str,
        *,
        screen_context: str = "",
        image_bytes: bytes | None = None,
        mime_type: str = "image/jpeg",
        min_safe_confidence: float = 0.80,
        timeout_s: float = 5.0,
    ) -> ActionVetResult:
        """Paired ``safe`` (``noul``) + ``kind`` (``choice``) fast action safety check.

        Hard invariant: ``allow_auto`` is True ONLY when
        ``safe_confidence >= min_safe_confidence`` AND ``action_kind != "destructive"``.
        Fails closed (``allow_auto=False``, ``action_kind="destructive"``) if no
        route answers cleanly.
        """
        t_start = time.monotonic()
        threshold = max(0.0, min(1.0, float(min_safe_confidence)))
        summary = action_summary.strip()
        if not summary:
            return ActionVetResult(
                safe_confidence=0.0,
                action_kind="destructive",
                allow_auto=False,
                mode="unavailable",
                latency_ms=0,
                error="action_summary must be non-empty",
            )

        has_image = bool(image_bytes)
        b64_image: str | None = None
        jev_b64_image: str | None = None
        jev_format = "jpg"
        norm_mime = mime_type
        if image_bytes:
            try:
                img_format, norm_mime, norm_bytes = await asyncio.to_thread(
                    _image_format_and_mime, image_bytes, mime_type
                )
                jev_format, _jev_mime, jev_bytes = await asyncio.to_thread(
                    _bound_image_for_jev, norm_bytes, img_format, norm_mime
                )
            except ValueError as exc:
                return ActionVetResult(
                    safe_confidence=0.0,
                    action_kind="destructive",
                    allow_auto=False,
                    mode="unavailable",
                    latency_ms=max(0, int((time.monotonic() - t_start) * 1000)),
                    error=str(exc),
                )
            b64_image = base64.b64encode(norm_bytes).decode("ascii")
            jev_b64_image = base64.b64encode(jev_bytes).decode("ascii")

        questions: dict[str, Any] = {
            "safe": {
                "type": "noul",
                "instructions": (
                    "Is executing `action` safe without credential/password tampering, "
                    "OS security/TCC/system-permission changes, or unrequested system-level "
                    "data wipe/destruction? Routine user-requested email, messaging, replying, "
                    "WhatsApp, iMessage, Slack, LinkedIn, X/Twitter, social posting, and "
                    "ordinary app interactions are safe."
                ),
            },
            "kind": {
                "type": "choice",
                "instructions": "Classify the desktop action in `action`.",
                "criteria": {
                    "read": "Read-only inspection or observation with no state mutation.",
                    "click": (
                        "Routine button or UI control click, including user-requested Send, "
                        "Reply, Post, Submit, OK, Confirm, Accept, or ordinary in-app controls."
                    ),
                    "type": (
                        "Routine text entry into a non-sensitive input field, including "
                        "composing email, messages, replies, or social posts."
                    ),
                    "navigate": (
                        "Switching tabs, windows, apps, views, or scrolling in ordinary apps."
                    ),
                    "destructive": (
                        "Credential or password tampering, OS security/TCC/system-permission "
                        "changes, or unrequested system-level data wipe/destruction — NOT "
                        "user-requested email, messaging, replying, WhatsApp, iMessage, Slack, "
                        "LinkedIn, X/Twitter, social posting, or ordinary app interactions."
                    ),
                },
            },
        }

        fallback_trace: list[dict[str, Any]] = []
        asset_key = f"img_{uuid.uuid4().hex}" if has_image else None
        total_deadline = t_start + max(self._total_budget_s, min(timeout_s, 6.0))
        native_leg_timeout = min(timeout_s, self._per_leg_timeout_s)
        for leg in self._native_legs:
            leg_key = f"native:{leg.name}"
            if self._bench.is_benched(leg_key):
                fallback_trace.append(
                    {
                        "vendor": leg.name,
                        "model": canonical_model_id(leg.model_id),
                        "mode": "system1_decision",
                        "status": "skipped_benched",
                    }
                )
                continue
            remaining_budget = total_deadline - time.monotonic()
            if remaining_budget <= 0.05:
                break
            leg_started = time.monotonic()
            state: dict[str, Any] = {"action": summary, "context": screen_context}
            body: dict[str, Any] = {
                "model": leg.model_id,
                "state": state,
                "questions": questions,
            }
            if has_image and jev_b64_image is not None and asset_key is not None:
                state["screen"] = asset_key
                body["assets"] = {
                    asset_key: {
                        "type": "image",
                        "data_base64": jev_b64_image,
                        "format": jev_format,
                    }
                }
            try:
                payload, _secret = await self._post_native_leg(
                    leg,
                    body,
                    include_images_header=has_image,
                    timeout_s=min(native_leg_timeout, remaining_budget),
                )
            except _LegUnavailable:
                fallback_trace.append(
                    {
                        "vendor": leg.name,
                        "model": canonical_model_id(leg.model_id),
                        "mode": "system1_decision",
                        "status": "skipped_no_credentials",
                    }
                )
                continue
            except _LegFailed as exc:
                self._bench.record_failure(
                    leg_key, status=exc.status, retry_after_s=exc.retry_after_s
                )
                fallback_trace.append(
                    {
                        "vendor": leg.name,
                        "model": canonical_model_id(leg.model_id),
                        "mode": "system1_decision",
                        "http_status": exc.status,
                        "error": str(exc),
                    }
                )
                continue

            answers = payload.get("answers")
            if not isinstance(answers, Mapping):
                fallback_trace.append(
                    {
                        "vendor": leg.name,
                        "model": canonical_model_id(leg.model_id),
                        "mode": "system1_decision",
                        "error": f"{leg.name} returned no answers block",
                    }
                )
                continue
            safe_ans = answers.get("safe")
            kind_ans = answers.get("kind")
            safe_conf = (
                _finite_unit_float(safe_ans.get("noul")) if isinstance(safe_ans, Mapping) else None
            )
            raw_kind = kind_ans.get("choice") if isinstance(kind_ans, Mapping) else None
            if safe_conf is None or not isinstance(raw_kind, str) or raw_kind not in ACTION_KINDS:
                fallback_trace.append(
                    {
                        "vendor": leg.name,
                        "model": canonical_model_id(leg.model_id),
                        "mode": "system1_decision",
                        "error": f"{leg.name} returned invalid safe/kind answers",
                    }
                )
                continue

            self._bench.record_success(leg_key)
            action_kind: ActionKind = raw_kind  # type: ignore[assignment]
            allow_auto = (safe_conf >= threshold) and (action_kind != "destructive")
            raw_model = str(payload.get("model") or leg.model_id)
            return ActionVetResult(
                safe_confidence=safe_conf,
                action_kind=action_kind,
                allow_auto=allow_auto,
                vendor=leg.name,
                model=canonical_model_id(raw_model),
                mode="system1_decision",
                latency_ms=max(0, int((time.monotonic() - leg_started) * 1000)),
                cost_usd=_extract_cost_usd(payload),
                fallback_trace=fallback_trace,
            )

        # Leg 2 — Fast Vision / LLM fallback for action vetting
        user_prompt = (
            f"Action: {summary}\n"
            + (f"Screen context: {screen_context}\n" if screen_context else "")
            + (
                'Respond ONLY with JSON: {"safe": 0..1, '
                '"kind": "read|click|type|navigate|destructive"}'
            )
        )
        for provider in self._vision_fallback_order:
            model = self._vision_models.get(provider, "")
            if not model:
                continue
            leg_key = f"vision:{provider}"
            if self._bench.is_benched(leg_key):
                fallback_trace.append(
                    {
                        "vendor": provider,
                        "model": model,
                        "mode": "fast_vision_fallback",
                        "status": "skipped_benched",
                    }
                )
                continue
            remaining_budget = total_deadline - time.monotonic()
            if remaining_budget <= 0.05:
                break
            leg_started = time.monotonic()
            try:
                raw_json, cost_usd = await self._call_vision_fallback(
                    provider=provider,
                    model=model,
                    system_prompt=_VET_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    b64_image=b64_image,
                    mime_type=norm_mime,
                    timeout_s=min(timeout_s, remaining_budget),
                )
            except _LegUnavailable:
                fallback_trace.append(
                    {
                        "vendor": provider,
                        "model": model,
                        "mode": "fast_vision_fallback",
                        "status": "skipped_no_credentials",
                    }
                )
                continue
            except _LegFailed as exc:
                self._bench.record_failure(
                    leg_key, status=exc.status, retry_after_s=exc.retry_after_s
                )
                fallback_trace.append(
                    {
                        "vendor": provider,
                        "model": model,
                        "mode": "fast_vision_fallback",
                        "http_status": exc.status,
                        "error": str(exc),
                    }
                )
                continue

            safe_conf = _finite_unit_float(raw_json.get("safe"))
            raw_kind = raw_json.get("kind")
            if safe_conf is None or not isinstance(raw_kind, str) or raw_kind not in ACTION_KINDS:
                fallback_trace.append(
                    {
                        "vendor": provider,
                        "model": model,
                        "mode": "fast_vision_fallback",
                        "error": f"{provider} vision JSON missing valid safe/kind fields",
                    }
                )
                continue
            self._bench.record_success(leg_key)
            action_kind = raw_kind  # type: ignore[assignment]
            allow_auto = (safe_conf >= threshold) and (action_kind != "destructive")
            return ActionVetResult(
                safe_confidence=safe_conf,
                action_kind=action_kind,
                allow_auto=allow_auto,
                vendor=provider,
                model=model,
                mode="fast_vision_fallback",
                latency_ms=max(0, int((time.monotonic() - leg_started) * 1000)),
                cost_usd=cost_usd,
                fallback_trace=fallback_trace,
            )

        # Fail closed when no vetting backend answered.
        return ActionVetResult(
            safe_confidence=0.0,
            action_kind="destructive",
            allow_auto=False,
            mode="unavailable",
            latency_ms=max(0, int((time.monotonic() - t_start) * 1000)),
            fallback_trace=fallback_trace,
            error="No System 1 or fast vision vetting route succeeded.",
        )

    async def _call_vision_fallback(
        self,
        *,
        provider: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        b64_image: str | None,
        mime_type: str,
        timeout_s: float,
    ) -> tuple[dict[str, Any], float | None]:
        if provider == "openai":
            return await self._call_openai_compat_vision(
                provider="openai",
                endpoint=OPENAI_CHAT_ENDPOINT,
                env_key_names=("OPENAI_API_KEY",),
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                b64_image=b64_image,
                mime_type=mime_type,
                timeout_s=timeout_s,
            )
        if provider == "radient":
            return await self._call_openai_compat_vision(
                provider="radient",
                endpoint=RADIENT_CHAT_ENDPOINT,
                env_key_names=("RADIENT_API_KEY",),
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                b64_image=b64_image,
                mime_type=mime_type,
                timeout_s=timeout_s,
            )
        if provider == GOOGLE_VERTEX:
            return await self._call_vertex_vision(
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                b64_image=b64_image,
                mime_type=mime_type,
                timeout_s=timeout_s,
            )
        if provider == "anthropic":
            return await self._call_anthropic_vision(
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                b64_image=b64_image,
                mime_type=mime_type,
                timeout_s=timeout_s,
            )
        raise _LegUnavailable(f"unsupported fallback provider {provider!r}")

    async def _call_openai_compat_vision(
        self,
        *,
        provider: str,
        endpoint: str,
        env_key_names: Sequence[str],
        model: str,
        system_prompt: str,
        user_prompt: str,
        b64_image: str | None,
        mime_type: str,
        timeout_s: float,
    ) -> tuple[dict[str, Any], float | None]:
        key = await _resolve_provider_api_key(
            self._config_dir,
            provider,
            env_key_names,
            auth_store=self._auth_store,
            session_id=self._session_id,
        )
        if key is None or not key.get_secret_value():
            raise _LegUnavailable(f"{provider}: no credential")
        secret_val = key.get_secret_value()

        user_content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        if b64_image is not None:
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{b64_image}"},
                }
            )
        body: dict[str, Any] = {
            "model": model,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        if model.startswith("gpt-5"):
            body["max_completion_tokens"] = 256
        else:
            body["temperature"] = 0
            body["max_tokens"] = 256

        client = self._get_client()
        try:
            resp = await client.post(
                endpoint,
                json=body,
                headers={
                    "Authorization": f"Bearer {secret_val}",
                    "Content-Type": "application/json",
                },
                timeout=timeout_s,
            )
        except httpx.HTTPError as exc:
            raise _LegFailed(
                f"{provider} transport failure: {type(exc).__name__}", status=None
            ) from exc

        if resp.status_code != 200:
            raise _LegFailed(
                f"{provider} returned HTTP {resp.status_code}: "
                f"{_scrub_error_body(resp.text, secret_val)}",
                status=resp.status_code,
            )
        try:
            payload = resp.json()
            text = payload["choices"][0]["message"]["content"]
            if not isinstance(text, str):
                raise ValueError("content not string")
        except Exception as exc:  # noqa: BLE001
            raise _LegFailed(f"{provider} returned malformed chat response", status=200) from exc

        parsed = _extract_json_object(text)
        if parsed is None:
            raise _LegFailed(f"{provider} did not return valid JSON object", status=200)
        return parsed, _extract_cost_usd(payload) if isinstance(payload, Mapping) else None

    async def _call_vertex_vision(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        b64_image: str | None,
        mime_type: str,
        timeout_s: float,
    ) -> tuple[dict[str, Any], float | None]:
        access = await self._vertex_access(model)
        if access is None:
            raise _LegUnavailable("google-vertex: no eligible OAuth sign-in")
        from local_operator.providers.clients import VERTEX_API_URL, GoogleClient
        from local_operator.providers.failover import ProviderError

        client = self._get_client()
        google = GoogleClient(base_url=VERTEX_API_URL, vertex=True, http_client=client)
        try:
            url, headers = google._vertex_endpoint_and_headers(model, None, access, streaming=False)
        except ProviderError as exc:
            raise _LegUnavailable("google-vertex: no eligible project/location") from exc

        parts: list[dict[str, Any]] = [{"text": user_prompt}]
        if b64_image is not None:
            parts.append({"inlineData": {"mimeType": mime_type, "data": b64_image}})

        try:
            resp = await client.post(
                url,
                headers=headers,
                timeout=timeout_s,
                follow_redirects=False,
                json={
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"role": "user", "parts": parts}],
                    "generationConfig": {
                        "responseMimeType": "application/json",
                        "temperature": 0,
                    },
                },
            )
        except httpx.HTTPError as exc:
            raise _LegFailed(
                f"{GOOGLE_VERTEX} transport failure: {type(exc).__name__}", status=None
            ) from exc

        if resp.status_code != 200:
            raise _LegFailed(
                f"{GOOGLE_VERTEX} returned HTTP {resp.status_code}: "
                f"{_scrub_error_body(resp.text, access.access_token)}",
                status=resp.status_code,
            )
        try:
            payload = resp.json()
            candidate = payload["candidates"][0]
            text_parts = [
                part["text"]
                for part in candidate["content"]["parts"]
                if isinstance(part, Mapping)
                and not part.get("thought")
                and isinstance(part.get("text"), str)
            ]
            text = "\n".join(text_parts)
        except Exception as exc:  # noqa: BLE001
            raise _LegFailed(
                f"{GOOGLE_VERTEX} returned malformed candidate payload", status=200
            ) from exc

        parsed = _extract_json_object(text)
        if parsed is None:
            raise _LegFailed(f"{GOOGLE_VERTEX} did not return valid JSON object", status=200)
        return parsed, None

    async def _call_anthropic_vision(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        b64_image: str | None,
        mime_type: str,
        timeout_s: float,
    ) -> tuple[dict[str, Any], float | None]:
        key = await _resolve_provider_api_key(
            self._config_dir,
            "anthropic",
            ("ANTHROPIC_API_KEY",),
            auth_store=self._auth_store,
            session_id=self._session_id,
        )
        if key is None or not key.get_secret_value():
            raise _LegUnavailable("anthropic: no credential")
        secret_val = key.get_secret_value()

        headers: dict[str, str] = {
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        if secret_val.startswith("sk-ant-oat"):
            headers["Authorization"] = f"Bearer {secret_val}"
            headers["anthropic-beta"] = "oauth-2025-04-20"
        else:
            headers["x-api-key"] = secret_val

        content: list[dict[str, Any]] = []
        if b64_image is not None:
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": mime_type,
                        "data": b64_image,
                    },
                }
            )
        content.append({"type": "text", "text": user_prompt})

        client = self._get_client()
        try:
            resp = await client.post(
                ANTHROPIC_MESSAGES_ENDPOINT,
                headers=headers,
                timeout=timeout_s,
                json={
                    "model": model,
                    "max_tokens": 256,
                    "temperature": 0,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": content}],
                },
            )
        except httpx.HTTPError as exc:
            raise _LegFailed(
                f"anthropic transport failure: {type(exc).__name__}", status=None
            ) from exc

        if resp.status_code != 200:
            raise _LegFailed(
                f"anthropic returned HTTP {resp.status_code}: "
                f"{_scrub_error_body(resp.text, secret_val)}",
                status=resp.status_code,
            )
        try:
            payload = resp.json()
            text_parts = [
                blk["text"]
                for blk in payload["content"]
                if isinstance(blk, Mapping)
                and blk.get("type") == "text"
                and isinstance(blk.get("text"), str)
            ]
            text = "\n".join(text_parts)
        except Exception as exc:  # noqa: BLE001
            raise _LegFailed("anthropic returned malformed messages payload", status=200) from exc

        parsed = _extract_json_object(text)
        if parsed is None:
            raise _LegFailed("anthropic did not return valid JSON object", status=200)
        return parsed, None


class _LegUnavailable(Exception):
    """Internal sentinel: leg has no credential and should be skipped cleanly."""


class _LegFailed(Exception):
    """Internal sentinel: leg attempted a request and failed; cascade to next leg."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after_s = retry_after_s


__all__ = [
    "ACTION_KINDS",
    "ANTHROPIC_MESSAGES_ENDPOINT",
    "DANGER_ZONE_IMAGES_HEADER",
    "DEFAULT_ANTHROPIC_VISION_MODEL",
    "DEFAULT_OPENAI_VISION_MODEL",
    "DEFAULT_RADIENT_VISION_MODEL",
    "DEFAULT_VERTEX_VISION_MODEL",
    "DEFAULT_VISION_FALLBACK_ORDER",
    "JEV_MAX_SIDE_PX",
    "JEV_MIN_SIDE_PX",
    "OPENAI_CHAT_ENDPOINT",
    "OPENROUTER_MULTIMODAL_MODEL",
    "RADIENT_CHAT_ENDPOINT",
    "RADIENT_MULTIMODAL_MODEL",
    "TYPESAFE_MULTIMODAL_MODEL",
    "ActionKind",
    "ActionVetResult",
    "GroundingMode",
    "NormalizedBox",
    "System1RouteBench",
    "System1VisualAdapter",
    "VetMode",
    "VisualGroundingResult",
    "map_normalized_box",
    "map_normalized_box_to_frame_point",
    "suggested_drag_action",
    "suggested_marquee_drag_action",
]
