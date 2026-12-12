"""Request-local evidence for ChatGPT's included-allowance → credits transition.

OpenAI help 12642688: included usage is spent first. A balance alone is not a
charge and the response that *reaches* 100% may still be included. Require a
previous successful call on this transport and the same exhausted, unreset
Codex window on this one. Neither WHAM account guesses nor reset credits enter
this path. We identify the pool, never a deduction or credit-to-USD exchange rate.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from local_operator.providers.account_policy import RESET_REPORT_MAX_AGE_MS


@dataclass(frozen=True)
class _Sample:
    at: float
    served_model: str
    exhausted: frozenset[tuple[str, int]]


# One previous response per (credential scope, ChatGPT workspace, model),
# scoped to the live session transport. No tokens or balances retained.
CreditHistory = dict[tuple[str, str, str], _Sample]


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        n = float(value)
    except (OverflowError, ValueError):
        return None
    return n if math.isfinite(n) else None


def _reset_ms(value: Any) -> int | None:
    # Same epoch convention as usage._openai_window: otherwise a past
    # millisecond reset looks like a seconds deadline thousands of years away.
    reset = _number(value)
    if reset is None or not reset.is_integer():
        return None
    return int(reset) if reset > 1_000_000_000_000 else int(reset) * 1000


class CodexFunding:
    def __init__(self, history: CreditHistory, scope: str, workspace: str, model: str) -> None:
        self.history = history
        self.key = (scope, workspace, model)
        self.started = time.time()
        # Consume before dispatch: a failure, missing telemetry or concurrent
        # request cannot reuse an earlier call's permission to infer a draw.
        self.previous = history.pop(self.key, None)
        self.windows: dict[str, tuple[Any, Any]] = {}
        self.available = False
        self.eligible = bool(workspace) and "spark" not in model.lower()

    def headers(self, headers: Mapping[str, str]) -> None:
        for name in ("primary", "secondary"):
            prefix = f"x-codex-{name}-"
            self.windows[name] = (
                headers.get(prefix + "used-percent"),
                headers.get(prefix + "reset-at"),
            )
        self.available = (
            headers.get("x-codex-credits-has-credits") == "true"
            and headers.get("x-codex-credits-unlimited") == "false"
            and (_number(headers.get("x-codex-credits-balance")) or 0) > 0
        )

    def event(self, payload: Mapping[str, Any]) -> None:
        # codex-rs/codex-api/src/rate_limits.rs: absent limit name means
        # default Codex. Never apply its credits to a special model cap.
        # A default name must not hide a conflicting special-pool ID.
        for key in ("metered_limit_name", "limit_name", "limit_id"):
            value = payload.get(key)
            if value is not None and str(value).strip().lower() != "codex":
                self.eligible = False
                return
        limits = payload.get("rate_limits")
        if isinstance(limits, Mapping):
            for name in ("primary", "secondary"):
                window = limits.get(name)
                if isinstance(window, Mapping):
                    self.windows[name] = (window.get("used_percent"), window.get("reset_at"))
        credits = payload.get("credits")
        if isinstance(credits, Mapping):
            self.available = (
                credits.get("has_credits") is True
                and credits.get("unlimited") is False
                and (_number(credits.get("balance")) or 0) > 0
            )

    def draw(self, served_model: str) -> bool:
        now = time.time()
        if not self.eligible or "spark" in served_model.lower() or not self.available:
            return False
        exhausted = frozenset(
            (name, reset_ms)
            for name, (used, raw_reset) in self.windows.items()
            if _number(used) == 100
            and (reset_ms := _reset_ms(raw_reset)) is not None
            and reset_ms > now * 1000
        )
        if not exhausted:
            return False
        self.history[self.key] = _Sample(now, served_model, exhausted)
        prior = self.previous
        return bool(
            prior
            and prior.served_model == served_model
            and 0 <= (self.started - prior.at) * 1000 <= RESET_REPORT_MAX_AGE_MS
            and exhausted.intersection(prior.exhausted)
        )
