"""Radient Voice Lock Stage A policy, fail-closed verification, and token filtering.

This module is deliberately **import-light** (standard library only, matching
``local_operator.stt.__init__`` and ``local_operator.stt.cleanup``) so the
cascade, HTTP clients, FastAPI routes, mobile bridge, and settings tests all
share ONE single source of truth for:

* the four ``stt.voice_lock.*`` settings keys, choices, defaults, and live
  config-file reader (:func:`configured_voice_lock`);
* the wire representation of ``speaker_isolation`` metadata
  (:class:`SpeakerIsolationResult`);
* the strict RFC §10.1 fail-closed response acceptance contract
  (:func:`validate_voiceprint_response`) and terminal error classification
  (:func:`classify_voiceprint_api_error`);
* token-faithful first-speaker word reconstruction
  (:func:`reconstruct_first_speaker`) for BYOK ``first_speaker`` mode.

Zero ML weights, models, or neural runtimes belong here or anywhere in the
client package (RFC §2, §10.2).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

__all__ = [
    "CODE_AUDIO_DURATION_EXCEEDED",
    "CODE_CONSENT_REQUIRED",
    "CODE_CONSENT_VERSION_STALE",
    "CODE_ENROLLMENT_AUDIO_INVALID",
    "CODE_ENROLLMENT_MULTI_SPEAKER_DETECTED",
    "CODE_ISOLATION_UNACKNOWLEDGED",
    "CODE_ISOLATION_UNAVAILABLE",
    "CODE_PERSONAL_AUTH_REQUIRED",
    "CODE_SPEAKER_ISOLATION_UNSUPPORTED_MODEL",
    "CODE_SPEAKER_ISOLATION_UNSUPPORTED_PROVIDER",
    "CODE_VOICE_PROFILE_NOT_FOUND",
    "CODE_VOICE_PROFILE_RECALIBRATION_REQUIRED",
    "DEFAULT_VOICE_LOCK_FAIL_MODE",
    "DEFAULT_VOICE_LOCK_MODE",
    "DEFAULT_VOICE_LOCK_PROFILE_ID",
    "DEFAULT_VOICE_LOCK_SENSITIVITY",
    "DEGRADED_PASSTHROUGH_OUTCOME",
    "DEGRADED_REASONS",
    "ENROLLMENT_QUALITY_REASON_CODES",
    "RAW_UNAVAILABLE_NO_VERBATIM_AND_VOICE_LOCK_FILTERED",
    "RAW_UNAVAILABLE_VOICE_LOCK_FILTERED",
    "TERMINAL_EMPTY_OUTCOMES",
    "VERIFIED_VOICEPRINT_OUTCOMES",
    "VOICE_LOCK_FAIL_MODES",
    "VOICE_LOCK_FAIL_MODE_KEY",
    "VOICE_LOCK_FAIL_OPEN_ERROR_CODES",
    "VOICE_LOCK_MODES",
    "VOICE_LOCK_MODE_KEY",
    "VOICE_LOCK_PROFILE_ID_KEY",
    "VOICE_LOCK_SENSITIVITIES",
    "VOICE_LOCK_SENSITIVITY_KEY",
    "InvalidVoiceLockConfig",
    "SpeakerIsolationResult",
    "VoiceLockConfig",
    "VoiceLockFailMode",
    "VoiceLockMode",
    "VoiceLockRejection",
    "VoiceLockSensitivity",
    "classify_voiceprint_api_error",
    "configured_voice_lock",
    "degraded_reason_for_fail_open_error",
    "degraded_reason_for_voiceprint_api_error",
    "degraded_reason_for_voiceprint_error",
    "extract_radient_enrollment_error",
    "extract_radient_error_code",
    "reconstruct_first_speaker",
    "resolve_voice_lock_config",
    "resolve_voice_lock_fail_mode",
    "resolve_voice_lock_mode",
    "resolve_voice_lock_profile_id",
    "resolve_voice_lock_sensitivity",
    "validate_voiceprint_response",
]

VoiceLockMode = Literal["off", "first_speaker", "voiceprint"]
VoiceLockSensitivity = Literal["relaxed", "standard", "strict"]
VoiceLockFailMode = Literal["closed", "degraded_passthrough"]

#: The four ``/settings`` keys owned by Stage A Voice Lock (RFC §10.2).
VOICE_LOCK_MODE_KEY = "stt.voice_lock.mode"
VOICE_LOCK_PROFILE_ID_KEY = "stt.voice_lock.profile_id"
VOICE_LOCK_SENSITIVITY_KEY = "stt.voice_lock.sensitivity"
VOICE_LOCK_FAIL_MODE_KEY = "stt.voice_lock.fail_mode"

VOICE_LOCK_MODES: tuple[VoiceLockMode, ...] = ("off", "first_speaker", "voiceprint")
VOICE_LOCK_SENSITIVITIES: tuple[VoiceLockSensitivity, ...] = ("relaxed", "standard", "strict")
VOICE_LOCK_FAIL_MODES: tuple[VoiceLockFailMode, ...] = ("closed", "degraded_passthrough")

DEFAULT_VOICE_LOCK_MODE: VoiceLockMode = "off"
DEFAULT_VOICE_LOCK_PROFILE_ID: str = "default"
DEFAULT_VOICE_LOCK_SENSITIVITY: VoiceLockSensitivity = "standard"
DEFAULT_VOICE_LOCK_FAIL_MODE: VoiceLockFailMode = "degraded_passthrough"

#: Exact ``raw_unavailable`` tokens matching agent-server (RFC §5.3 / M5).
RAW_UNAVAILABLE_VOICE_LOCK_FILTERED = "voice_lock_filtered"
RAW_UNAVAILABLE_NO_VERBATIM_AND_VOICE_LOCK_FILTERED = "provider_no_verbatim_and_voice_lock_filtered"

#: Outcomes accepted as verified Stage A voiceprint results (RFC §10.1 / B3).
VERIFIED_VOICEPRINT_OUTCOMES: frozenset[str] = frozenset(
    {"matched", "no_target_speech", "insufficient_audio"}
)
#: Verified outcomes that MUST yield an empty terminal transcript without error or fallback.
TERMINAL_EMPTY_OUTCOMES: frozenset[str] = frozenset({"no_target_speech", "insufficient_audio"})
DEGRADED_PASSTHROUGH_OUTCOME = "degraded_passthrough"

#: Closed vocabulary of ``speaker_isolation.degraded_reason`` enum tokens shared
#: between ``agent-server`` and the daemon/clients.
DEGRADED_REASONS: frozenset[str] = frozenset(
    {
        "insufficient_audio",
        "low_confidence_short_audio",
        "no_speaker_spans",
        "profile_not_found",
        "profile_recalibration_required",
        "audio_duration_exceeded",
        "audio_decode_failed",
        "verifier_unavailable",
        "personal_auth_required",
        "unsupported_provider",
        "consent_required",
    }
)
#: Wire parse shape for ``degraded_reason`` tokens (bounded snake_case ASCII,
#: normalized to lowercase; rejects whitespace, punctuation, and oversized prose).
_DEGRADED_REASON_RE = re.compile(r"^[a-z0-9_]{1,64}\Z")

#: Wire error codes aligned with agent-server ``internal/errors/errors.go`` and RFC §10.1.
CODE_PERSONAL_AUTH_REQUIRED = "personal_auth_required"
CODE_ISOLATION_UNAVAILABLE = "isolation_unavailable"
CODE_ISOLATION_UNACKNOWLEDGED = "isolation_unacknowledged"
CODE_VOICE_PROFILE_NOT_FOUND = "voice_profile_not_found"
CODE_VOICE_PROFILE_RECALIBRATION_REQUIRED = "voice_profile_recalibration_required"
CODE_AUDIO_DURATION_EXCEEDED = "audio_duration_exceeded"
CODE_SPEAKER_ISOLATION_UNSUPPORTED_PROVIDER = "speaker_isolation_unsupported_provider"
CODE_SPEAKER_ISOLATION_UNSUPPORTED_MODEL = "speaker_isolation_unsupported_model"
CODE_CONSENT_REQUIRED = "consent_required"
CODE_CONSENT_VERSION_STALE = "consent_version_stale"
CODE_ENROLLMENT_MULTI_SPEAKER_DETECTED = "enrollment_multi_speaker_detected"
CODE_ENROLLMENT_AUDIO_INVALID = "enrollment_audio_invalid"

#: Voice Lock / speaker-isolation machine error codes that silently fail open
#: to unfiltered standard STT on Desktop Computer Voice when
#: ``fail_mode == "degraded_passthrough"`` (the default).
VOICE_LOCK_FAIL_OPEN_ERROR_CODES: frozenset[str] = frozenset(
    (
        CODE_ISOLATION_UNAVAILABLE,
        CODE_ISOLATION_UNACKNOWLEDGED,
        CODE_VOICE_PROFILE_NOT_FOUND,
        CODE_VOICE_PROFILE_RECALIBRATION_REQUIRED,
        CODE_PERSONAL_AUTH_REQUIRED,
        CODE_CONSENT_REQUIRED,
        CODE_CONSENT_VERSION_STALE,
        CODE_SPEAKER_ISOLATION_UNSUPPORTED_PROVIDER,
        CODE_SPEAKER_ISOLATION_UNSUPPORTED_MODEL,
        CODE_AUDIO_DURATION_EXCEEDED,
        CODE_ENROLLMENT_AUDIO_INVALID,
    )
)

#: Bounded allowlist of enrollment audio quality reason codes that
#: ``agent-server`` nests under ``details.reason`` when returning top-level
#: ``code="enrollment_audio_invalid"``. Only tokens in this set are promoted to
#: the wire ``detail.code`` so arbitrary upstream strings can never be
#: reflected as machine codes.
ENROLLMENT_QUALITY_REASON_CODES: frozenset[str] = frozenset(
    (
        "enrollment_too_short",
        "enrollment_too_long",
        "enrollment_low_snr",
        "enrollment_clipped",
        CODE_ENROLLMENT_MULTI_SPEAKER_DETECTED,
    )
)

#: Small container rounding slack beyond reported audio duration (RFC §5.4).
_TIMESTAMP_SLACK_S = 0.25

#: Maximum length of a voice profile identifier (``"default"`` or ``vp_<24hex>``).
_MAX_PROFILE_ID_LEN = 128

#: HTTP statuses preserved verbatim on Voice Lock terminal failures so clients
#: can distinguish auth, profile state, pre-dispatch rejection, and outage.
_PRESERVED_VOICE_LOCK_STATUSES = frozenset({400, 401, 402, 403, 404, 409, 413, 422, 429, 503})


class InvalidVoiceLockConfig(ValueError):
    """A caller named an invalid Voice Lock mode, sensitivity, fail mode, or profile id."""


class VoiceLockRejection(RuntimeError):
    """A terminal fail-closed Voice Lock refusal.

    Raised when ``mode == "voiceprint"`` cannot verify speaker isolation: missing
    personal OAuth credentials, a non-canonical hub destination, an upstream
    error, or an old/contradictory server response lacking explicit
    ``speaker_isolation`` acknowledgement (RFC §10.1 / B3). Never triggers
    retries or BYOK fall-forward.
    """

    def __init__(self, code: str, *, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class VoiceLockConfig:
    """Effective Stage A Voice Lock settings for one transcription request."""

    mode: VoiceLockMode = DEFAULT_VOICE_LOCK_MODE
    profile_id: str = DEFAULT_VOICE_LOCK_PROFILE_ID
    sensitivity: VoiceLockSensitivity = DEFAULT_VOICE_LOCK_SENSITIVITY
    fail_mode: VoiceLockFailMode = DEFAULT_VOICE_LOCK_FAIL_MODE

    @property
    def is_voiceprint(self) -> bool:
        return self.mode == "voiceprint"

    @property
    def is_first_speaker(self) -> bool:
        return self.mode == "first_speaker"


def _str_tuple(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(str(item) for item in raw if isinstance(item, str) and item)


def _opt_finite_float(raw: Any) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    return val if math.isfinite(val) else None


def _nonneg_int(raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        return 0
    return raw if raw >= 0 else 0


def _opt_degraded_reason(raw: Any, *, degraded: bool) -> str | None:
    """Parse an optional ``degraded_reason`` token; only kept when ``degraded`` is True."""
    if not degraded or not isinstance(raw, str):
        return None
    token = raw.lower()
    if not _DEGRADED_REASON_RE.fullmatch(token):
        return None
    return token


@dataclass(frozen=True)
class SpeakerIsolationResult:
    """Wire representation of ``speaker_isolation`` metadata (RFC §5.3).

    Mirrors ``agent-server/internal/responses/tool.go::SpeakerIsolationMetadata``
    field-for-field so desktop, mobile, and CLI consumers read one contract.
    """

    applied: bool
    mode: str
    outcome: str
    degraded: bool = False
    profile_id: str = ""
    model_id: str = ""
    sensitivity: str = ""
    speakers_detected: int = 0
    target_speakers_kept: tuple[str, ...] = ()
    matched_speakers: tuple[str, ...] = ()
    rejected_speakers: tuple[str, ...] = ()
    target_confidence: float | None = None
    top_match_confidence: float | None = None
    unassigned_words_dropped: int = 0
    background_words_filtered: int = 0
    filter_latency_ms: int | None = None
    degraded_reason: str | None = None

    def __post_init__(self) -> None:
        # Enforce closed regex + degraded=False clearing on direct construction
        # as well as ``from_mapping`` so unvalidated or non-degraded reasons
        # never leak into wire serialization.
        cleaned = _opt_degraded_reason(self.degraded_reason, degraded=self.degraded)
        if cleaned != self.degraded_reason:
            object.__setattr__(self, "degraded_reason", cleaned)

    @classmethod
    def from_mapping(cls, raw: Any) -> SpeakerIsolationResult | None:
        """Parse a dict or Pydantic model strictly; return ``None`` if malformed.

        Security-critical acknowledgement fields (``applied``, ``degraded``,
        ``mode``, ``outcome``) are type-checked strictly (no truthy coercion of
        strings/ints) so an old or misbehaving server fails closed as
        ``isolation_unacknowledged``.
        """
        if raw is None:
            return None
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            dump = getattr(raw, "model_dump", None)
            if callable(dump):
                dumped = dump()
                if not isinstance(dumped, Mapping):
                    return None
                raw = dumped
            else:
                return None

        applied = raw.get("applied")
        degraded = raw.get("degraded")
        mode = raw.get("mode")
        outcome = raw.get("outcome")
        if not isinstance(applied, bool) or not isinstance(degraded, bool):
            return None
        if not isinstance(mode, str) or not mode.strip():
            return None
        if not isinstance(outcome, str) or not outcome.strip():
            return None

        latency_raw = raw.get("filter_latency_ms")
        filter_latency_ms = (
            latency_raw
            if isinstance(latency_raw, int)
            and not isinstance(latency_raw, bool)
            and latency_raw >= 0
            else None
        )
        profile_id = raw.get("profile_id")
        model_id = raw.get("model_id")
        sensitivity = raw.get("sensitivity")
        return cls(
            applied=applied,
            mode=mode.strip(),
            outcome=outcome.strip(),
            degraded=degraded,
            profile_id=profile_id.strip() if isinstance(profile_id, str) else "",
            model_id=model_id.strip() if isinstance(model_id, str) else "",
            sensitivity=sensitivity.strip() if isinstance(sensitivity, str) else "",
            speakers_detected=_nonneg_int(raw.get("speakers_detected")),
            target_speakers_kept=_str_tuple(raw.get("target_speakers_kept")),
            matched_speakers=_str_tuple(raw.get("matched_speakers")),
            rejected_speakers=_str_tuple(raw.get("rejected_speakers")),
            target_confidence=_opt_finite_float(raw.get("target_confidence")),
            top_match_confidence=_opt_finite_float(raw.get("top_match_confidence")),
            unassigned_words_dropped=_nonneg_int(raw.get("unassigned_words_dropped")),
            background_words_filtered=_nonneg_int(raw.get("background_words_filtered")),
            filter_latency_ms=filter_latency_ms,
            degraded_reason=_opt_degraded_reason(raw.get("degraded_reason"), degraded=degraded),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the canonical JSON wire shape."""
        payload: dict[str, Any] = {
            "applied": self.applied,
            "mode": self.mode,
            "outcome": self.outcome,
            "degraded": self.degraded,
            "speakers_detected": self.speakers_detected,
            "unassigned_words_dropped": self.unassigned_words_dropped,
            "background_words_filtered": self.background_words_filtered,
        }
        if self.profile_id:
            payload["profile_id"] = self.profile_id
        if self.model_id:
            payload["model_id"] = self.model_id
        if self.sensitivity:
            payload["sensitivity"] = self.sensitivity
        if self.target_speakers_kept:
            payload["target_speakers_kept"] = list(self.target_speakers_kept)
        if self.matched_speakers:
            payload["matched_speakers"] = list(self.matched_speakers)
        if self.rejected_speakers:
            payload["rejected_speakers"] = list(self.rejected_speakers)
        if self.target_confidence is not None:
            payload["target_confidence"] = self.target_confidence
        if self.top_match_confidence is not None:
            payload["top_match_confidence"] = self.top_match_confidence
        if self.filter_latency_ms is not None:
            payload["filter_latency_ms"] = self.filter_latency_ms
        if self.degraded and self.degraded_reason:
            payload["degraded_reason"] = self.degraded_reason
        return payload


def resolve_voice_lock_mode(value: str | None, *, allow_none_alias: bool = False) -> VoiceLockMode:
    """Validate a Voice Lock mode, defaulting absent/empty to ``"off"``."""
    if value is None or not str(value).strip():
        return DEFAULT_VOICE_LOCK_MODE
    mode = str(value).strip().lower()
    if allow_none_alias and mode == "none":
        return "off"
    if mode not in VOICE_LOCK_MODES:
        allowed = ", ".join(VOICE_LOCK_MODES)
        raise InvalidVoiceLockConfig(
            f"Unknown Voice Lock mode {value!r}. Expected one of: {allowed}."
        )
    return mode  # type: ignore[return-value]


def resolve_voice_lock_profile_id(value: str | None) -> str:
    """Validate a voice profile id, defaulting absent/empty to ``"default"``."""
    if value is None or not str(value).strip():
        return DEFAULT_VOICE_LOCK_PROFILE_ID
    cleaned = str(value).strip()
    if len(cleaned) > _MAX_PROFILE_ID_LEN or any(ord(ch) < 32 for ch in cleaned):
        raise InvalidVoiceLockConfig("Invalid Voice Lock profile id.")
    return cleaned


def resolve_voice_lock_sensitivity(value: str | None) -> VoiceLockSensitivity:
    """Validate a Voice Lock sensitivity preset, defaulting to ``"standard"``."""
    if value is None or not str(value).strip():
        return DEFAULT_VOICE_LOCK_SENSITIVITY
    preset = str(value).strip().lower()
    if preset not in VOICE_LOCK_SENSITIVITIES:
        allowed = ", ".join(VOICE_LOCK_SENSITIVITIES)
        raise InvalidVoiceLockConfig(
            f"Unknown Voice Lock sensitivity {value!r}. Expected one of: {allowed}."
        )
    return preset  # type: ignore[return-value]


def resolve_voice_lock_fail_mode(value: str | None) -> VoiceLockFailMode:
    """Validate a Voice Lock fail mode, defaulting absent/empty to ``"degraded_passthrough"``."""
    if value is None or not str(value).strip():
        return DEFAULT_VOICE_LOCK_FAIL_MODE
    fail_mode = str(value).strip().lower()
    if fail_mode not in VOICE_LOCK_FAIL_MODES:
        allowed = ", ".join(VOICE_LOCK_FAIL_MODES)
        raise InvalidVoiceLockConfig(
            f"Unknown Voice Lock fail mode {value!r}. Expected one of: {allowed}."
        )
    return fail_mode  # type: ignore[return-value]


def resolve_voice_lock_config(
    base: VoiceLockConfig,
    *,
    mode: str | None = None,
    profile_id: str | None = None,
    sensitivity: str | None = None,
    fail_mode: str | None = None,
) -> VoiceLockConfig:
    """Overlay explicit per-request Voice Lock form fields onto ``base``.

    Enforces RFC §5.3 pairing semantics on explicit per-request overrides:
    * An explicit ``profile_id`` with omitted/blank ``mode`` implies
      ``effective_mode = "voiceprint"``.
    * Explicit ``profile_id`` or ``sensitivity`` paired with
      ``effective_mode != "voiceprint"`` raises :class:`InvalidVoiceLockConfig`
      (mapped to HTTP 422 by routes).
    * Persisted ``base.profile_id`` / ``base.sensitivity`` stay harmless when
      ``base.mode == "off"`` and no per-request overrides are passed.
    """
    has_mode = mode is not None and bool(str(mode).strip())
    has_profile = profile_id is not None and bool(str(profile_id).strip())
    has_sensitivity = sensitivity is not None and bool(str(sensitivity).strip())
    has_fail_mode = fail_mode is not None and bool(str(fail_mode).strip())

    if has_mode:
        effective_mode = resolve_voice_lock_mode(mode, allow_none_alias=True)
    elif has_profile:
        effective_mode = "voiceprint"
    else:
        effective_mode = base.mode

    if has_profile:
        effective_profile = resolve_voice_lock_profile_id(profile_id)
        if effective_mode != "voiceprint":
            raise InvalidVoiceLockConfig(
                "voice_profile_id may only be paired with speaker_isolation='voiceprint'."
            )
    else:
        effective_profile = base.profile_id

    if has_sensitivity:
        effective_sensitivity = resolve_voice_lock_sensitivity(sensitivity)
        if effective_mode != "voiceprint":
            raise InvalidVoiceLockConfig(
                "isolation_sensitivity is only valid when speaker_isolation='voiceprint'."
            )
    else:
        effective_sensitivity = base.sensitivity

    effective_fail_mode = (
        resolve_voice_lock_fail_mode(fail_mode) if has_fail_mode else base.fail_mode
    )
    return VoiceLockConfig(
        mode=effective_mode,
        profile_id=effective_profile,
        sensitivity=effective_sensitivity,
        fail_mode=effective_fail_mode,
    )


def configured_voice_lock(source: Any) -> VoiceLockConfig:
    """Read live ``stt.voice_lock.*`` settings from ``config.yml`` on disk.

    Re-reads the file per call (matching :func:`~local_operator.stt.cleanup.configured_cleanup`)
    so edits from Settings, the TUI, or another process take effect immediately
    on the next dictation take without restarting the daemon. Unset/empty
    ``fail_mode`` (or an absent/empty ``config.yml`` / ``stt`` / ``voice_lock``
    section) resolves to :data:`DEFAULT_VOICE_LOCK_FAIL_MODE`
    (``"degraded_passthrough"``). Any unreadable/corrupted ``config.yml``,
    wrong-type ``stt`` / ``stt.voice_lock`` section, or non-empty malformed
    ``fail_mode`` value fails strictly closed (``"closed"``) rather than
    silently widening to passthrough (S-3 / S-7).
    """
    directory = getattr(source, "config_dir", source)
    if directory is None:
        return VoiceLockConfig()
    try:
        from local_operator.config import read_config_values

        values = read_config_values(Path(directory))
    except Exception:  # noqa: BLE001 — unreadable config fails strictly closed (S-3)
        return VoiceLockConfig(fail_mode="closed")
    if not isinstance(values, Mapping):
        # ``read_config_values`` returns ``{}`` when ``config.yml`` is absent or
        # empty and ``None`` when an existing file cannot be read or parsed.
        return VoiceLockConfig(fail_mode="closed")
    stt_section = values.get("stt")
    if stt_section is None:
        return VoiceLockConfig()
    if not isinstance(stt_section, Mapping):
        return VoiceLockConfig(fail_mode="closed")
    vl = stt_section.get("voice_lock")
    if vl is None:
        return VoiceLockConfig()
    if not isinstance(vl, Mapping):
        return VoiceLockConfig(fail_mode="closed")

    def _safe_str(key: str) -> str | None:
        raw = vl.get(key)
        return raw if isinstance(raw, str) else None

    try:
        mode = resolve_voice_lock_mode(_safe_str("mode"))
    except InvalidVoiceLockConfig:
        mode = DEFAULT_VOICE_LOCK_MODE
    try:
        profile_id = resolve_voice_lock_profile_id(_safe_str("profile_id"))
    except InvalidVoiceLockConfig:
        profile_id = DEFAULT_VOICE_LOCK_PROFILE_ID
    try:
        sensitivity = resolve_voice_lock_sensitivity(_safe_str("sensitivity"))
    except InvalidVoiceLockConfig:
        sensitivity = DEFAULT_VOICE_LOCK_SENSITIVITY
    raw_fail_mode = vl.get("fail_mode")
    if raw_fail_mode is None or (isinstance(raw_fail_mode, str) and not raw_fail_mode.strip()):
        fail_mode: VoiceLockFailMode = DEFAULT_VOICE_LOCK_FAIL_MODE
    elif isinstance(raw_fail_mode, str):
        try:
            fail_mode = resolve_voice_lock_fail_mode(raw_fail_mode)
        except InvalidVoiceLockConfig:
            # S-7: any non-empty malformed fail_mode fails strictly closed.
            fail_mode = "closed"
    else:
        # S-7: non-string YAML scalars/collections fail strictly closed.
        fail_mode = "closed"
    return VoiceLockConfig(
        mode=mode,
        profile_id=profile_id,
        sensitivity=sensitivity,
        fail_mode=fail_mode,
    )


def validate_voiceprint_response(
    raw_metadata: Any,
    *,
    fail_mode: VoiceLockFailMode,
    attended_composer: bool,
) -> SpeakerIsolationResult:
    """Enforce the RFC §10.1 (B3) fail-closed acceptance contract for ``voiceprint``.

    Accepts a response ONLY when:
    1. Verified voiceprint match/abstention:
       ``applied is True``, ``mode == "voiceprint"``, ``degraded is False``,
       and ``outcome in ("matched", "no_target_speech", "insufficient_audio")``.
    2. Explicit attended degraded passthrough:
       ``fail_mode == "degraded_passthrough"`` AND ``attended_composer is True``
       AND ``applied is False``, ``mode == "voiceprint"``, ``degraded is True``,
       ``outcome == "degraded_passthrough"``.

    Any missing, malformed, or contradictory ``speaker_isolation`` metadata
    (for example from an older server or proxy that ignored Voice Lock fields)
    fails closed with :class:`VoiceLockRejection` carrying
    ``code="isolation_unacknowledged"``.
    """
    meta = SpeakerIsolationResult.from_mapping(raw_metadata)
    if meta is None:
        raise VoiceLockRejection(
            CODE_ISOLATION_UNACKNOWLEDGED,
            status_code=502,
            detail=(
                "Voice Lock refused the transcription because the server response did not "
                "include valid speaker_isolation verification metadata."
            ),
        )
    if meta.mode != "voiceprint":
        raise VoiceLockRejection(
            CODE_ISOLATION_UNACKNOWLEDGED,
            status_code=502,
            detail=(
                f"Voice Lock refused the transcription because the server reported "
                f"speaker_isolation.mode={meta.mode!r} instead of 'voiceprint'."
            ),
        )
    if (
        meta.applied is True
        and meta.degraded is False
        and meta.outcome in VERIFIED_VOICEPRINT_OUTCOMES
    ):
        return meta
    if (
        meta.applied is False
        and meta.degraded is True
        and meta.outcome == DEGRADED_PASSTHROUGH_OUTCOME
    ):
        if fail_mode == "degraded_passthrough" and attended_composer:
            return meta
        raise VoiceLockRejection(
            CODE_ISOLATION_UNACKNOWLEDGED,
            status_code=503,
            detail=(
                "Voice Lock rejected degraded unfiltered passthrough: degraded passthrough "
                "requires explicit attended composer opt-in."
            ),
        )
    raise VoiceLockRejection(
        CODE_ISOLATION_UNACKNOWLEDGED,
        status_code=502,
        detail=(
            "Voice Lock refused the transcription because the server returned "
            f"contradictory speaker_isolation metadata (applied={meta.applied}, "
            f"degraded={meta.degraded}, outcome={meta.outcome!r})."
        ),
    )


def extract_radient_error_code(exc: Any) -> str:
    """Pull a stable machine error code off an ``APIError`` or its JSON body."""
    direct = getattr(exc, "code", None)
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    details = getattr(exc, "details", None)
    if isinstance(details, Mapping):
        for key in ("error_code", "code"):
            val = details.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    body = getattr(exc, "body", None)
    if isinstance(body, str) and body.strip():
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = None
        if isinstance(parsed, Mapping):
            for key in ("error_code", "code"):
                val = parsed.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
            for container_key in ("detail", "error"):
                nested = parsed.get(container_key)
                if isinstance(nested, Mapping):
                    for key in ("error_code", "code"):
                        val = nested.get(key)
                        if isinstance(val, str) and val.strip():
                            return val.strip()
    return ""


def _extract_radient_error_details(exc: Any) -> Mapping[str, Any] | None:
    """Pull the structured ``details`` mapping off an ``APIError`` or its JSON body."""
    # ``APIError`` initializes ``self.details`` to ``{}`` when built from a raw
    # response body (``api_error_from_exception``), so require a non-empty
    # mapping before skipping JSON body inspection.
    direct = getattr(exc, "details", None)
    if isinstance(direct, Mapping) and direct:
        return direct
    body = getattr(exc, "body", None)
    if isinstance(body, str) and body.strip():
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = None
        if isinstance(parsed, Mapping):
            top = parsed.get("details")
            if isinstance(top, Mapping) and top:
                return top
            for container_key in ("detail", "error"):
                nested = parsed.get(container_key)
                if isinstance(nested, Mapping):
                    nested_details = nested.get("details")
                    if isinstance(nested_details, Mapping) and nested_details:
                        return nested_details
    return None


def extract_radient_enrollment_error(exc: Any) -> tuple[str, int | None]:
    """Extract ``(effective_code, sample_index)`` from a Radient enrollment ``APIError``.

    When ``agent-server`` rejects an enrollment or calibration sample with
    top-level ``code="enrollment_audio_invalid"``, it reports the specific audio
    quality cause in ``details.reason`` (such as ``enrollment_too_short`` or
    ``enrollment_low_snr``) and the 0-based clip index in ``details.sample_index``.
    Promoting only reasons in :data:`ENROLLMENT_QUALITY_REASON_CODES` lets UI
    walkthroughs render targeted guidance for the failing phrase without ever
    reflecting untrusted upstream strings as machine error codes.
    """
    code = extract_radient_error_code(exc)
    details = _extract_radient_error_details(exc)
    if details is None:
        return code, None

    if code == CODE_ENROLLMENT_AUDIO_INVALID:
        raw_reason = details.get("reason")
        if isinstance(raw_reason, str):
            reason = raw_reason.strip()
            if reason in ENROLLMENT_QUALITY_REASON_CODES:
                code = reason

    sample_index: int | None = None
    raw_index = details.get("sample_index")
    if isinstance(raw_index, int) and not isinstance(raw_index, bool) and 0 <= raw_index <= 10:
        sample_index = raw_index

    return code, sample_index


def _default_code_for_status(status_code: int) -> str:
    return {
        400: "bad_request",
        401: CODE_PERSONAL_AUTH_REQUIRED,
        402: "stt_quota",
        403: CODE_PERSONAL_AUTH_REQUIRED,
        404: CODE_VOICE_PROFILE_NOT_FOUND,
        409: CODE_VOICE_PROFILE_RECALIBRATION_REQUIRED,
        413: "payload_too_large",
        422: "invalid_request",
        429: "rate_limited",
        503: CODE_ISOLATION_UNAVAILABLE,
    }.get(status_code, CODE_ISOLATION_UNAVAILABLE)


def classify_voiceprint_api_error(exc: Any) -> tuple[int, str, str]:
    """Map an upstream Radient ``APIError`` under ``voiceprint`` onto ``(status, code, detail)``.

    Unlike the standard cascade mapper (which folds 4xx/503 into 502 so a walk
    can treat them uniformly), Voice Lock is terminal and clients must react to
    specific statuses and machine codes (403 ``personal_auth_required``,
    404 ``voice_profile_not_found``, 409 ``voice_profile_recalibration_required``,
    503 ``isolation_unavailable``, 400 ``audio_duration_exceeded``).
    """
    raw_status = getattr(exc, "status_code", None)
    code = extract_radient_error_code(exc)
    message = str(exc).strip() or "Voice Lock transcription failed."

    if raw_status is None:
        return 503, code or CODE_ISOLATION_UNAVAILABLE, message

    if raw_status in _PRESERVED_VOICE_LOCK_STATUSES:
        return raw_status, code or _default_code_for_status(raw_status), message

    if raw_status >= 500:
        return 503, code or CODE_ISOLATION_UNAVAILABLE, message

    return 502, code or CODE_ISOLATION_UNAVAILABLE, message


#: Mapping from zero-prior-spend Voice Lock machine error codes onto closed
#: :data:`DEGRADED_REASONS` tokens eligible for attended best-effort fallback.
_DEGRADED_REASON_BY_ERROR_CODE: dict[str, str] = {
    CODE_PERSONAL_AUTH_REQUIRED: "personal_auth_required",
    CODE_SPEAKER_ISOLATION_UNSUPPORTED_PROVIDER: "unsupported_provider",
    CODE_SPEAKER_ISOLATION_UNSUPPORTED_MODEL: "unsupported_provider",
    CODE_VOICE_PROFILE_NOT_FOUND: "profile_not_found",
    CODE_VOICE_PROFILE_RECALIBRATION_REQUIRED: "profile_recalibration_required",
    CODE_CONSENT_REQUIRED: "consent_required",
    CODE_CONSENT_VERSION_STALE: "consent_required",
    CODE_ISOLATION_UNAVAILABLE: "verifier_unavailable",
    CODE_AUDIO_DURATION_EXCEEDED: "audio_duration_exceeded",
    CODE_ENROLLMENT_AUDIO_INVALID: "audio_decode_failed",
}


def degraded_reason_for_voiceprint_error(
    code: str,
    status_code: int | None = None,
) -> str | None:
    """Classify a zero-prior-spend Voice Lock error for attended best-effort fallback.

    Returns a closed :data:`DEGRADED_REASONS` token when the failure occurred
    before billable transcription and is eligible for attended composer
    best-effort fallback. Returns ``None`` for terminal failures that must never
    re-upload or fall back:

    * ``isolation_unacknowledged`` (HTTP 200 tamper / unacknowledged metadata),
    * HTTP 402 / 413 / 429 quota, payload, or rate-limit refusals,
    * HTTP 400 ``bad_request``, 2xx, or 3xx redirect responses,
    * any unrecognized or absent error code.
    """
    if status_code is not None and (status_code in (402, 413, 429) or 200 <= status_code < 400):
        return None
    normalized = (code or "").strip().lower()
    if not normalized or normalized == CODE_ISOLATION_UNACKNOWLEDGED:
        return None
    return _DEGRADED_REASON_BY_ERROR_CODE.get(normalized)


def degraded_reason_for_voiceprint_api_error(exc: Any) -> str | None:
    """Classify an upstream ``APIError`` for attended best-effort fallback.

    Requires an explicit allowlisted Voice Lock machine ``error_code``/``code``
    in :data:`_DEGRADED_REASON_BY_ERROR_CODE`. Transport errors
    (``status_code is None``, including ``requests`` timeouts and dropped
    connections after upload), 2xx/3xx responses, vendor quota/credit refusals
    (matching :data:`~local_operator.stt.errors.PROVIDER_CREDIT_MARKERS`), and
    bare/HTML HTTP responses (such as proxy 503 or bodyless 401/403/404/409
    without an explicit Voice Lock error code) return ``None`` so the client
    never re-uploads audio that may already have been billed or intercepted.
    """
    raw_status = getattr(exc, "status_code", None)
    if raw_status is None or isinstance(raw_status, bool) or not isinstance(raw_status, int):
        return None
    body = getattr(exc, "body", None)
    credit_haystack = body if isinstance(body, str) and body else str(exc)
    if credit_haystack:
        from local_operator.stt.errors import PROVIDER_CREDIT_MARKERS

        lowered = credit_haystack.lower()
        if any(marker in lowered for marker in PROVIDER_CREDIT_MARKERS):
            return None
    raw_code = extract_radient_error_code(exc)
    if not raw_code:
        return None
    return degraded_reason_for_voiceprint_error(raw_code, raw_status)


def degraded_reason_for_fail_open_error(
    code: str,
    status_code: int | None = None,
    *,
    exc: Any = None,
) -> str | None:
    """Classify a Voice Lock failure for silent fail-open on Desktop Computer Voice.

    Voice Lock is a background-noise/bystander filter rather than a biometric
    security gate when ``fail_mode == "degraded_passthrough"``. Any Voice Lock
    or isolation error, upstream 5xx, or transport error silently falls back to
    standard unfiltered STT, while genuine billing/rate-limit/payload/input
    refusals (402, 413, 429, vendor credit exhaustion, 400 ``bad_request``)
    surface honestly instead of being masked.
    """
    raw_status = getattr(exc, "status_code", status_code) if exc is not None else status_code
    if raw_status in (402, 413, 429) or status_code in (402, 413, 429):
        return None
    if exc is not None:
        body = getattr(exc, "body", None)
        credit_haystack = body if isinstance(body, str) and body else str(exc)
        if credit_haystack:
            from local_operator.stt.errors import PROVIDER_CREDIT_MARKERS

            lowered = credit_haystack.lower()
            if any(marker in lowered for marker in PROVIDER_CREDIT_MARKERS):
                return None
    normalized = (code or "").strip().lower()
    if normalized == "bad_request" and (raw_status == 400 or status_code == 400):
        return None
    mapped = _DEGRADED_REASON_BY_ERROR_CODE.get(normalized)
    if mapped is not None:
        return mapped
    if normalized in VOICE_LOCK_FAIL_OPEN_ERROR_CODES:
        return "verifier_unavailable"
    if raw_status is None or (isinstance(raw_status, int) and raw_status >= 500):
        return "verifier_unavailable"
    if isinstance(status_code, int) and status_code >= 500:
        return "verifier_unavailable"
    return None


def _valid_word_timestamps(start: Any, end: Any, audio_duration_s: float | None) -> bool:
    if isinstance(start, bool) or isinstance(end, bool):
        return False
    if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
        return False
    s, e = float(start), float(end)
    if not (math.isfinite(s) and math.isfinite(e)):
        return False
    if s < 0.0 or e <= s:
        return False
    if (
        audio_duration_s is not None
        and not isinstance(audio_duration_s, bool)
        and isinstance(audio_duration_s, (int, float))
        and math.isfinite(float(audio_duration_s))
        and float(audio_duration_s) > 0.0
    ):
        if e > float(audio_duration_s) + _TIMESTAMP_SLACK_S:
            return False
    return True


def reconstruct_first_speaker(
    words: Sequence[Mapping[str, Any]],
    *,
    include_audio_events: bool = False,
    audio_duration_s: float | None = None,
) -> tuple[str, SpeakerIsolationResult]:
    """Reconstruct only the first detected speaker's tokens from diarized words.

    Mirrors ``agent-server/internal/services/voice_lock_isolation.go``
    (RFC §5.4):

    1. Every ``type == "word"`` token MUST carry a non-empty ``speaker_id`` and
       valid finite timestamps; unassigned/invalid tokens are dropped and
       counted in ``unassigned_words_dropped`` (never defaulted to
       ``"speaker_0"``).
    2. The first valid word token in index order selects ``first_speaker``.
    3. Original tokens are concatenated in order without forced ``" ".join()``
       (preserving punctuation, contractions, and non-space-delimited CJK/Thai
       scripts), buffering at most one interior ``type == "spacing"`` token
       across dropped bystander spans so leading/trailing/double spaces never
       appear.
    """
    valid_word_indices: set[int] = set()
    seen_speakers: list[str] = []
    seen_set: set[str] = set()
    unassigned_dropped = 0
    first_speaker = ""

    for idx, token in enumerate(words):
        if not isinstance(token, Mapping) or token.get("type") != "word":
            continue
        raw_spk = token.get("speaker_id")
        spk = raw_spk.strip() if isinstance(raw_spk, str) else ""
        if not spk or not _valid_word_timestamps(
            token.get("start"), token.get("end"), audio_duration_s
        ):
            unassigned_dropped += 1
            continue
        valid_word_indices.add(idx)
        if spk not in seen_set:
            seen_set.add(spk)
            seen_speakers.append(spk)
        if not first_speaker:
            first_speaker = spk

    pieces: list[str] = []
    has_kept_any = False
    pending_spacing = ""
    kept_words = 0
    background_words_filtered = 0

    for idx, token in enumerate(words):
        if not isinstance(token, Mapping):
            continue
        kind = token.get("type")
        token_text = token.get("text")
        if not isinstance(token_text, str):
            continue
        if kind == "word":
            if idx not in valid_word_indices:
                continue
            spk = str(token.get("speaker_id") or "").strip()
            if spk == first_speaker:
                if has_kept_any and pending_spacing:
                    pieces.append(pending_spacing)
                pieces.append(token_text)
                has_kept_any = True
                pending_spacing = ""
                kept_words += 1
            else:
                background_words_filtered += 1
        elif kind == "audio_event":
            if not include_audio_events:
                continue
            raw_spk = token.get("speaker_id")
            spk = raw_spk.strip() if isinstance(raw_spk, str) else ""
            if spk and spk == first_speaker:
                if has_kept_any and pending_spacing:
                    pieces.append(pending_spacing)
                pieces.append(token_text)
                has_kept_any = True
                pending_spacing = ""
        elif kind == "spacing":
            if has_kept_any and not pending_spacing:
                pending_spacing = token_text

    reconstructed = "".join(pieces)
    kept_tuple = (first_speaker,) if first_speaker and kept_words > 0 else ()
    rejected_tuple = tuple(s for s in seen_speakers if s not in kept_tuple)
    metadata = SpeakerIsolationResult(
        applied=True,
        mode="first_speaker",
        outcome="matched" if kept_words > 0 else "no_target_speech",
        degraded=False,
        speakers_detected=len(seen_speakers),
        target_speakers_kept=kept_tuple,
        matched_speakers=kept_tuple,
        rejected_speakers=rejected_tuple,
        unassigned_words_dropped=unassigned_dropped,
        background_words_filtered=background_words_filtered,
    )
    return reconstructed, metadata
